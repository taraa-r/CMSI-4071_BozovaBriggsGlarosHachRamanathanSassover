import type { AnalyzeItem } from "./api.ts";

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const DOWNLOAD_TIMEOUT_MS = 12_000;
const FORMATS_MESSAGE =
  "RealEye can't check this type of image. It can only check JPEG, PNG and still (non-animated) WebP images.";
type ImageMime = NonNullable<AnalyzeItem["mime_type"]>;

class ImageDownloadError extends Error {}

function detectMime(bytes: Uint8Array): ImageMime {
  const startsWith = (signature: number[], offset = 0) =>
    signature.every((byte, index) => bytes[offset + index] === byte);

  if (startsWith([0xff, 0xd8, 0xff])) return "image/jpeg";
  if (startsWith([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) return "image/png";
  if (startsWith([0x52, 0x49, 0x46, 0x46]) && startsWith([0x57, 0x45, 0x42, 0x50], 8)) {
    // The VP8X feature flags follow the four-byte chunk tag and four-byte length.
    if (startsWith([0x56, 0x50, 0x38, 0x58], 12) && (bytes[20] & 0x02)) {
      throw new ImageDownloadError(
        "Animated WebP images are unsupported. RealEye can only check JPEG, PNG and still WebP images.",
      );
    }
    return "image/webp";
  }
  throw new ImageDownloadError(FORMATS_MESSAGE);
}

export async function downloadImage(url: string | null, signal: AbortSignal) {
  signal.throwIfAborted();
  try {
    const source = url ? new URL(url) : null;
    if (!source || !["https:", "http:"].includes(source.protocol) || source.username || source.password) {
      throw new ImageDownloadError("This image is embedded or uses an address RealEye cannot read.");
    }

    const response = await fetch(source, {
      credentials: "omit",
      referrerPolicy: "no-referrer",
      signal: AbortSignal.any([signal, AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS)]),
    });
    if (!response.ok || !response.body) throw new Error("Image response was unavailable");

    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
      if (Number(response.headers.get("content-length")) > MAX_IMAGE_BYTES) {
        throw new ImageDownloadError("This image exceeds the 10 MiB limit.");
      }
      for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
        signal.throwIfAborted();
        size += chunk.value.byteLength;
        if (size > MAX_IMAGE_BYTES) throw new ImageDownloadError("This image exceeds the 10 MiB limit.");
        chunks.push(chunk.value);
      }
    } finally {
      void reader.cancel().catch(() => {});
    }

    signal.throwIfAborted();
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    const mimeType = detectMime(bytes);
    return { mimeType, bytes };
  } catch (error) {
    signal.throwIfAborted();
    if (error instanceof ImageDownloadError) throw error;
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new ImageDownloadError("This image took too long to download.");
    }
    throw new ImageDownloadError("RealEye couldn’t download this image. The site may restrict access.");
  }
}

/** Base64-encode the file without changing its bytes or embedded credentials. */
export function encodeImage(bytes: Uint8Array): string {
  const chunks: string[] = [];
  const chunkSize = 32 * 1024;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    chunks.push(String.fromCharCode(...bytes.subarray(offset, offset + chunkSize)));
  }
  return btoa(chunks.join(""));
}

/** Build a small, local preview after the server has validated the original image. */
export async function makeImageThumbnail(bytes: Uint8Array, mime: ImageMime): Promise<Blob | undefined> {
  try {
    const bitmap = await createImageBitmap(new Blob([bytes], { type: mime }));
    try {
      const scale = Math.min(1, 128 / Math.max(bitmap.width, bitmap.height));
      const canvas = new OffscreenCanvas(
        Math.max(1, Math.round(bitmap.width * scale)),
        Math.max(1, Math.round(bitmap.height * scale)),
      );
      const context = canvas.getContext("2d");
      if (!context) return;
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      return await canvas.convertToBlob();
    } finally {
      bitmap.close();
    }
  } catch {
    return undefined;
  }
}
