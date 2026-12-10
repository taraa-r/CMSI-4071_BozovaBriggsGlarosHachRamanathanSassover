// Download an image for a scan and check it against the server's image limits before upload, so
// a skipped card can say exactly what's wrong. Also base64-encodes images and makes the small
// previews shown in the results list.

import type { AnalyzeItem } from "./api.ts";

type ImageMime = NonNullable<AnalyzeItem["mime_type"]>;
type ImageSize = { width: number; height: number };

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const DOWNLOAD_TIMEOUT_MS = 12_000;
// Longest side of the preview shown on a result card, in pixels.
const THUMBNAIL_MAX_SIDE = 128;
// Bytes encoded at a time, so String.fromCharCode never gets too many arguments.
const BASE64_CHUNK_BYTES = 32 * 1024;

// The server's image limits (server/app/image_validation.py, SRS 5.5.3). Checked here too, so
// the card can say which limit an image breaks instead of the server's general error.
const MIN_SIDE = 32;
const MAX_SIDE = 4096;
const MAX_PIXELS = 16_000_000;

const FORMATS_MESSAGE =
  "RealEye can't check this type of image. It can only check JPEG, PNG and still (non-animated) WebP images.";
const ANIMATED_MESSAGE =
  "Animated WebP images are unsupported. RealEye can only check JPEG, PNG and still WebP images.";
const TOO_LARGE_MESSAGE = "This image exceeds the 10 MiB limit.";
export const DAMAGED_IMAGE_MESSAGE = "RealEye couldn't read this image. The file may be damaged or incomplete.";

/* ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * File formats. Each format starts with a fixed signature; its header gives the image's size at
 * fixed byte offsets (JPEG: inside its frame header segment).
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ */

const JPEG_SIGNATURE = [0xff, 0xd8, 0xff];
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const RIFF_SIGNATURE = [0x52, 0x49, 0x46, 0x46]; // "RIFF"
const WEBP_SIGNATURE = [0x57, 0x45, 0x42, 0x50]; // "WEBP", after the RIFF size
const WEBP_SIGNATURE_OFFSET = 8;
const VP8X_TAG = [0x56, 0x50, 0x38, 0x58]; // "VP8X", the extended WebP header

// PNG: the IHDR chunk comes first; width and height are 4-byte big-endian numbers.
const PNG_WIDTH_OFFSET = 16;
const PNG_HEIGHT_OFFSET = 20;
const PNG_SIZE_BYTES = 8;

// WebP: the first chunk's four-letter tag says which header follows.
const WEBP_CHUNK_TAG_OFFSET = 12;
const WEBP_CHUNK_TAG_LENGTH = 4;
const VP8X_FLAGS_OFFSET = 20;
const VP8X_ANIMATION_FLAG = 0x02;
// Extended: canvas width and height minus one, as 3-byte little-endian numbers.
const VP8X_WIDTH_OFFSET = 24;
const VP8X_HEIGHT_OFFSET = 27;
const VP8X_SIZE_BYTES = 6;
// Lossy: 14-bit width and height after the frame start code.
const VP8_WIDTH_OFFSET = 26;
const VP8_HEIGHT_OFFSET = 28;
const VP8_SIZE_BYTES = 4;
// Lossless: two 14-bit sizes minus one, packed after the signature byte.
const VP8L_BITS_OFFSET = 21;
const VP8L_SIZE_BYTES = 4;
const VP8L_HEIGHT_SHIFT = 14;
const FOURTEEN_BITS = 0x3fff;
const BITS_PER_BYTE = 8;

// JPEG: a list of segments, each starting with 0xFF and a marker byte.
const JPEG_FIRST_SEGMENT_OFFSET = 2; // after the start-of-image marker
const JPEG_MARKER_PREFIX = 0xff; // also a fill byte when repeated
const JPEG_START_OF_IMAGE = 0xd8;
const JPEG_TEMPORARY = 0x01;
const JPEG_RESTART_FIRST = 0xd0;
const JPEG_RESTART_LAST = 0xd7;
const JPEG_FRAME_FIRST = 0xc0; // frame headers (SOF) are 0xC0-0xCF, except the three below
const JPEG_FRAME_LAST = 0xcf;
const JPEG_NOT_FRAME = [0xc4, 0xc8, 0xcc]; // Huffman tables, reserved, arithmetic coding
const JPEG_END_OF_IMAGE = 0xd9;
const JPEG_START_OF_SCAN = 0xda; // image data follows
const JPEG_SEGMENT_HEADER_BYTES = 4; // marker and 2-byte length
const JPEG_HEIGHT_OFFSET = 5; // inside a frame header, after its length and precision
const JPEG_WIDTH_OFFSET = 7;

/** A download problem whose message is shown to the user as is. */
class ImageDownloadError extends Error {}

/**
 * Read an image's width and height from its file header, without decoding the image.
 *
 * @param bytes The image file.
 * @param mime Its type, from detectMime.
 * @returns The size in pixels, or null if the header can't be read.
 */
export function readImageSize(bytes: Uint8Array, mime: ImageMime): ImageSize | null {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const fits = (offset: number, length: number) => offset + length <= bytes.length;

  switch (mime) {
    case "image/png":
      return fits(PNG_WIDTH_OFFSET, PNG_SIZE_BYTES)
        ? { width: view.getUint32(PNG_WIDTH_OFFSET), height: view.getUint32(PNG_HEIGHT_OFFSET) }
        : null;
    case "image/webp":
      return readWebpSize(bytes, view, fits);
    case "image/jpeg":
      return readJpegSize(bytes, view, fits);
  }
}

/**
 * Read a WebP's size from its extended (VP8X), lossy (VP8) or lossless (VP8L) header.
 *
 * @param bytes The image file.
 * @param view A DataView over the same bytes.
 * @param fits Whether a number of bytes at an offset are inside the file.
 * @returns The size in pixels, or null if the header can't be read.
 */
function readWebpSize(
  bytes: Uint8Array,
  view: DataView,
  fits: (offset: number, length: number) => boolean,
): ImageSize | null {
  const tag = String.fromCharCode(
    ...bytes.subarray(WEBP_CHUNK_TAG_OFFSET, WEBP_CHUNK_TAG_OFFSET + WEBP_CHUNK_TAG_LENGTH),
  );
  const read24 = (offset: number) =>
    bytes[offset] | (bytes[offset + 1] << BITS_PER_BYTE) | (bytes[offset + 2] << (2 * BITS_PER_BYTE));

  if (tag === "VP8X" && fits(VP8X_WIDTH_OFFSET, VP8X_SIZE_BYTES)) {
    return { width: read24(VP8X_WIDTH_OFFSET) + 1, height: read24(VP8X_HEIGHT_OFFSET) + 1 };
  }
  if (tag === "VP8 " && fits(VP8_WIDTH_OFFSET, VP8_SIZE_BYTES)) {
    return {
      width: view.getUint16(VP8_WIDTH_OFFSET, true) & FOURTEEN_BITS,
      height: view.getUint16(VP8_HEIGHT_OFFSET, true) & FOURTEEN_BITS,
    };
  }
  if (tag === "VP8L" && fits(VP8L_BITS_OFFSET, VP8L_SIZE_BYTES)) {
    const bits = view.getUint32(VP8L_BITS_OFFSET, true);
    return { width: (bits & FOURTEEN_BITS) + 1, height: ((bits >> VP8L_HEIGHT_SHIFT) & FOURTEEN_BITS) + 1 };
  }
  return null;
}

/**
 * Read a JPEG's size from its frame header (SOF), the first segment that gives it.
 *
 * @param bytes The image file.
 * @param view A DataView over the same bytes.
 * @param fits Whether a number of bytes at an offset are inside the file.
 * @returns The size in pixels, or null if the image data or the end of the file comes first.
 */
function readJpegSize(
  bytes: Uint8Array,
  view: DataView,
  fits: (offset: number, length: number) => boolean,
): ImageSize | null {
  const isFrameHeader = (marker: number) =>
    marker >= JPEG_FRAME_FIRST && marker <= JPEG_FRAME_LAST && !JPEG_NOT_FRAME.includes(marker);
  const endsSearch = (marker: number) => marker === JPEG_END_OF_IMAGE || marker === JPEG_START_OF_SCAN;
  const atSegment = (offset: number) => fits(offset, JPEG_SEGMENT_HEADER_BYTES) && bytes[offset] === JPEG_MARKER_PREFIX;

  let offset = JPEG_FIRST_SEGMENT_OFFSET;
  // Walk the segments until a frame header, the image data, the end, or a broken segment.
  while (atSegment(offset) && !isFrameHeader(bytes[offset + 1]) && !endsSearch(bytes[offset + 1])) {
    offset = nextJpegSegment(bytes, view, offset);
  }

  const found = atSegment(offset) && isFrameHeader(bytes[offset + 1]);
  return found && fits(offset + JPEG_HEIGHT_OFFSET, JPEG_SEGMENT_HEADER_BYTES)
    ? { width: view.getUint16(offset + JPEG_WIDTH_OFFSET), height: view.getUint16(offset + JPEG_HEIGHT_OFFSET) }
    : null;
}

/**
 * Find where the next JPEG segment starts.
 *
 * @param bytes The image file.
 * @param view A DataView over the same bytes.
 * @param offset Where the current segment starts (its 0xFF byte).
 * @returns The next segment's offset: one byte on for a fill byte, two for a marker with no
 *   length, otherwise past the segment's stated length.
 */
function nextJpegSegment(bytes: Uint8Array, view: DataView, offset: number): number {
  const marker = bytes[offset + 1];
  if (marker === JPEG_MARKER_PREFIX) return offset + 1;
  const hasNoLength =
    marker === JPEG_START_OF_IMAGE ||
    marker === JPEG_TEMPORARY ||
    (marker >= JPEG_RESTART_FIRST && marker <= JPEG_RESTART_LAST);
  return hasNoLength ? offset + 2 : offset + 2 + view.getUint16(offset + 2);
}

/**
 * Check a downloaded image against the server's size limits.
 *
 * @param bytes The image file.
 * @param mime Its type.
 * @throws ImageDownloadError naming the limit the image breaks, or saying it's damaged when its
 *   size can't be read.
 */
function checkImageSize(bytes: Uint8Array, mime: ImageMime) {
  const size = readImageSize(bytes, mime);
  if (!size || size.width === 0 || size.height === 0) throw new ImageDownloadError(DAMAGED_IMAGE_MESSAGE);
  if (Math.min(size.width, size.height) < MIN_SIDE) {
    throw new ImageDownloadError(`This image is too small to check. Each side must be at least ${MIN_SIDE} pixels.`);
  }
  if (Math.max(size.width, size.height) > MAX_SIDE) {
    throw new ImageDownloadError(
      `This image is too large to check. Each side must be ${MAX_SIDE.toLocaleString("en-US")} pixels or less.`,
    );
  }
  if (size.width * size.height > MAX_PIXELS) {
    throw new ImageDownloadError("This image is too large to check. It can have at most 16 million pixels.");
  }
}

/**
 * Tell an image's type from its first bytes, ignoring what the website says it is.
 *
 * @param bytes The image file.
 * @returns "image/jpeg", "image/png" or "image/webp".
 * @throws ImageDownloadError for an animated WebP or any other format.
 */
function detectMime(bytes: Uint8Array): ImageMime {
  const startsWith = (signature: number[], offset = 0) =>
    signature.every((byte, index) => bytes[offset + index] === byte);

  if (startsWith(JPEG_SIGNATURE)) return "image/jpeg";
  if (startsWith(PNG_SIGNATURE)) return "image/png";
  if (startsWith(RIFF_SIGNATURE) && startsWith(WEBP_SIGNATURE, WEBP_SIGNATURE_OFFSET)) {
    // Only the extended header can mark a WebP as animated.
    if (startsWith(VP8X_TAG, WEBP_CHUNK_TAG_OFFSET) && bytes[VP8X_FLAGS_OFFSET] & VP8X_ANIMATION_FLAG) {
      throw new ImageDownloadError(ANIMATED_MESSAGE);
    }
    return "image/webp";
  }
  throw new ImageDownloadError(FORMATS_MESSAGE);
}

/**
 * Download an image's original file, without cookies or the page's address, and check that the
 * server can accept it.
 *
 * @param url The image's address, or null when the page gave none RealEye can read.
 * @param signal Cancels the download.
 * @returns The file and its type.
 * @throws ImageDownloadError with a message for the user when the address can't be read, the
 *   download fails or takes too long, or the file breaks a limit; an AbortError when cancelled.
 */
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

    const bytes = await readLimitedBody(response, response.body, signal);
    const mimeType = detectMime(bytes);
    checkImageSize(bytes, mimeType);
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

/**
 * Read a download's body, stopping as soon as it passes MAX_IMAGE_BYTES.
 *
 * @param response The download's response, for its stated length.
 * @param body Its body stream.
 * @param signal Cancels the download.
 * @returns The whole file.
 * @throws ImageDownloadError when the file is over the limit; the stream's error if reading fails;
 *   an AbortError when cancelled.
 */
async function readLimitedBody(
  response: Response,
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
): Promise<Uint8Array> {
  const reader = body.getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    if (Number(response.headers.get("content-length")) > MAX_IMAGE_BYTES) {
      throw new ImageDownloadError(TOO_LARGE_MESSAGE);
    }
    // Read until the stream ends; stop early once the file is too large.
    for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
      signal.throwIfAborted();
      size += chunk.value.byteLength;
      if (size > MAX_IMAGE_BYTES) throw new ImageDownloadError(TOO_LARGE_MESSAGE);
      chunks.push(chunk.value);
    }
  } finally {
    void reader.cancel().catch(() => {});
  }

  signal.throwIfAborted();
  const bytes = new Uint8Array(size);
  let offset = 0;
  // Join the chunks into one array.
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

/**
 * Base64-encode the file without changing its bytes or embedded credentials.
 *
 * @param bytes The file.
 * @returns Its base64 text.
 */
export function encodeImage(bytes: Uint8Array): string {
  const chunks: string[] = [];
  // Turn the bytes into text a chunk at a time.
  for (let offset = 0; offset < bytes.length; offset += BASE64_CHUNK_BYTES) {
    chunks.push(String.fromCharCode(...bytes.subarray(offset, offset + BASE64_CHUNK_BYTES)));
  }
  return btoa(chunks.join(""));
}

/**
 * Build a small, local preview after the server has validated the original image.
 *
 * @param bytes The image file.
 * @param mime Its type.
 * @returns A PNG at most THUMBNAIL_MAX_SIDE on its longer side, or undefined if the image can't
 *   be drawn.
 */
export async function makeImageThumbnail(bytes: Uint8Array, mime: ImageMime): Promise<Blob | undefined> {
  try {
    const bitmap = await createImageBitmap(new Blob([bytes], { type: mime }));
    try {
      const scale = Math.min(1, THUMBNAIL_MAX_SIDE / Math.max(bitmap.width, bitmap.height));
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
