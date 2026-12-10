// The steps of a scan that don't touch the popup's React state: find the active tab, run the
// extractors inside the page, and send eligible items to the server.

import { analyze, ApiError, friendlyApiError, type AnalyzeItem, type ItemResult } from "./api.ts";
import {
  extractSelectedTextBlocks,
  extractVisibleTextBlocks,
  getMarkedElementOrder,
  type ExtractedTextBlock,
} from "./extract.ts";
import { discoverImages, type ImageCandidate } from "./imageDiscovery.ts";
import { downloadImage, encodeImage, makeImageThumbnail } from "./imageDownload.ts";
import type { ScanMode } from "./popupTypes";
import type { SkippedDisplayItem } from "./resultList";

/** Most items the server accepts in one request (docs/api-contract.md). */
export const MAX_ITEMS_PER_REQUEST = 10;
export const MAX_IMAGES_PER_SCAN = 15;
/** Most text and image items one scan sends for analysis. Skipped items don't count. */
export const MAX_ITEMS_PER_SCAN = 100;
export type ScanChoice = "text" | "text_and_images";
export class ScanPageError extends Error {}

/** A text block found in the page, with every field filled in. */
export interface ScanBlock {
  id: string;
  text: string;
  selector: string;
  skipped?: boolean;
  skipExplanation?: string;
}

export interface ImagePreview {
  alt: string;
  thumbnail?: Blob;
}

/** Display data for a finished scan. Original image bytes are kept out of the outcome. */
export interface ScanOutcome {
  results: ItemResult[];
  skipped: SkippedDisplayItem[];
  // item_id -> the text that was scanned
  texts: Map<string, string>;
  // item_id -> the data-realeye-element-id of its element on the page
  domMarkers: Map<string, string>;
  // The data-realeye-element-ids of the scanned text and images, in page order
  pageOrder: string[];
  images: Map<string, ImagePreview>;
  textError?: string;
  // Text blocks left out because the scan reached MAX_ITEMS_PER_SCAN
  uncheckedCount?: number;
  // True when the page had more than MAX_IMAGES_PER_SCAN images to check; only the first ones were
  imageLimitReached?: boolean;
}

/**
 * Find the tab the user is looking at.
 *
 * @returns The active tab of the current window, or undefined if there is none.
 */
export async function getActiveTab(): Promise<chrome.tabs.Tab | undefined> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

/**
 * Run the extractor for a scan mode inside the page.
 *
 * @param tabId The tab to scan.
 * @param mode "screen" runs extractVisibleTextBlocks; "selected" runs extractSelectedTextBlocks.
 * @returns The extracted blocks and the document they came from.
 * @throws Error when Chrome does not allow scripts on the page (for example chrome:// pages).
 */
async function extractBlocks(tabId: number, mode: ScanMode) {
  const extractionFunction = (mode === "screen" ? extractVisibleTextBlocks : extractSelectedTextBlocks) as (
    ...args: unknown[]
  ) => unknown;
  try {
    const [injection] = await chrome.scripting.executeScript({
      target: { tabId },
      func: extractionFunction,
    });
    return {
      blocks: (injection.result ?? []) as Array<ExtractedTextBlock | string>,
      documentId: injection.documentId,
    };
  } catch {
    throw new ScanPageError("Chrome does not allow RealEye to scan this page.");
  }
}

/**
 * Fill in missing fields of extracted blocks, so every block has an id, text and selector.
 *
 * @param extractedBlocks The blocks returned by the page.
 * @returns One ScanBlock per extracted block, in the same order. Missing ids get a new UUID.
 */
export function normalizeBlocks(extractedBlocks: Array<ExtractedTextBlock | string>): ScanBlock[] {
  return extractedBlocks.map((block) =>
    typeof block === "string"
      ? { id: crypto.randomUUID(), text: block, selector: "" }
      : {
          id: block.id ?? crypto.randomUUID(),
          text: block.text ?? "",
          selector: block.selector ?? "",
          skipped: block.skipped === true,
          skipExplanation: block.skipExplanation,
        },
  );
}

/**
 * The error message for a scan that found no text.
 *
 * @param mode The scan mode.
 * @returns A sentence telling the user what to try.
 */
export function noContentMessage(mode: ScanMode, choice: ScanChoice): string {
  if (choice === "text_and_images") {
    return mode === "screen"
      ? "No eligible text or images were visible. Scroll to the page content and try again."
      : "No eligible text or images were selected. Select webpage content and try again.";
  }
  return mode === "screen"
    ? "No eligible visible text was found in the current viewport. Scroll to the article content and try again."
    : "No text was selected on this page. Select webpage text and try again.";
}

/**
 * Whether a request failed because the RealEye server couldn't be reached at all (not started,
 * or the network is down), rather than with an error response.
 * @param error The error the request threw.
 * @returns True if the server couldn't be reached.
 */
function serverUnreachable(error: unknown): boolean {
  return error instanceof ApiError && error.status === null;
}

/**
 * Shown for a text the server rejected along with the rest of its batch. The extension already
 * left out text of the wrong length, and a missing model gets its own error (model_unavailable),
 * so the reason is the language. Same wording as the server's per-item explanation.
 */
export const UNANALYZED_TEXT_EXPLANATION = "Not analyzed: the text does not appear to be English.";

/**
 * An "unable to analyze" result for a text in a batch the server rejected as having nothing it
 * could analyze (no_analyzable_items).
 * @param itemId The text's item id.
 * @returns A result shaped like the server's.
 */
function unanalyzedText(itemId: string): ItemResult {
  return {
    item_id: itemId,
    type: "text",
    overall_state: "unable_to_analyze",
    conflict: false,
    warning_evidence: [],
    classifier: { status: "unsupported", estimate_kind: "model_estimate" },
    c2pa: { status: "not_applicable" },
    synthid: { status: "not_applicable" },
    limitations: [],
    explanation: UNANALYZED_TEXT_EXPLANATION,
  };
}

/** Only the per-scan opt-in path runs image discovery and enables image retrieval. */
export async function scanPage(
  tab: { id: number; url: string },
  mode: ScanMode,
  choice: ScanChoice,
  signal: AbortSignal,
): Promise<ScanOutcome> {
  signal.throwIfAborted();
  const extracted = await extractBlocks(tab.id, mode);
  const blocks = normalizeBlocks(extracted.blocks);
  signal.throwIfAborted();

  let images: ImageCandidate[] = [];
  let imageLimitReached = false;
  if (choice === "text_and_images") {
    try {
      const [injection] = await chrome.scripting.executeScript({
        target: extracted.documentId
          ? { tabId: tab.id, documentIds: [extracted.documentId] }
          : { tabId: tab.id },
        func: discoverImages,
        // Ask for one more than the limit, to tell whether any images are left out.
        args: [mode, MAX_IMAGES_PER_SCAN + 1] as [ScanMode, number],
      });
      const found = injection.result ?? [];
      imageLimitReached = found.length > MAX_IMAGES_PER_SCAN;
      images = found.slice(0, MAX_IMAGES_PER_SCAN);
    } catch {
      throw new ScanPageError("RealEye couldn’t read images on this page. You can try a text scan.");
    }
  }

  signal.throwIfAborted();
  if (blocks.length === 0 && images.length === 0) throw new ScanPageError(noContentMessage(mode, choice));
  const outcome = await analyzeContent(blocks, images, tab.url, signal);
  if (imageLimitReached) outcome.imageLimitReached = true;
  outcome.pageOrder = await readPageOrder(tab.id, extracted.documentId);
  return outcome;
}

/**
 * Read the page order of the scanned text and images, so results can be listed in that order.
 *
 * @param tabId The scanned tab.
 * @param documentId The scanned document, when Chrome reported it.
 * @returns The marker ids in page order, or an empty list if the page can't be read (for example
 *   after it navigated away); the results then keep the order they were scanned in.
 */
async function readPageOrder(tabId: number, documentId?: string): Promise<string[]> {
  try {
    const [injection] = await chrome.scripting.executeScript({
      target: documentId ? { tabId, documentIds: [documentId] } : { tabId },
      func: getMarkedElementOrder,
    });
    return injection.result ?? [];
  } catch {
    return [];
  }
}

async function analyzeContent(
  blocks: ScanBlock[],
  images: ImageCandidate[],
  pageUrl: string,
  signal: AbortSignal,
): Promise<ScanOutcome> {
  const outcome: ScanOutcome = {
    results: [],
    skipped: [],
    texts: new Map(),
    domMarkers: new Map(),
    pageOrder: [],
    images: new Map(),
  };
  const scan = { scan_id: crypto.randomUUID(), page_url: pageUrl, scan_time: new Date().toISOString() };
  const send = (items: AnalyzeItem[], requestSignal = signal) => analyze({ ...scan, items }, requestSignal);
  const textItems: AnalyzeItem[] = [];
  // Images keep their own limit; text gets the rest of the scan's items, in page order.
  const textCap = Math.max(0, MAX_ITEMS_PER_SCAN - images.length);

  for (const block of blocks) {
    const itemId = crypto.randomUUID();
    outcome.texts.set(itemId, block.text);
    if (block.skipped) {
      outcome.skipped.push({
        item_id: itemId,
        domMarkerId: block.id,
        text: block.text,
        explanation: block.skipExplanation ?? "Unable to analyze",
      });
    } else if (textItems.length >= textCap) {
      outcome.uncheckedCount = (outcome.uncheckedCount ?? 0) + 1;
    } else {
      outcome.domMarkers.set(itemId, block.id);
      textItems.push({ item_id: itemId, type: "text", text: block.text });
    }
  }

  for (let index = 0; index < textItems.length; index += MAX_ITEMS_PER_REQUEST) {
    const batch = textItems.slice(index, index + MAX_ITEMS_PER_REQUEST);
    try {
      const response = await send(batch);
      outcome.results.push(...response.results);
    } catch (error) {
      signal.throwIfAborted();
      // The server rejects a batch in which no text could be analyzed because none of it is
      // English. Show each of its texts as unable to analyze and go on with the next batch.
      if (error instanceof ApiError && error.code === "no_analyzable_items") {
        outcome.results.push(...batch.map((item) => unanalyzedText(item.item_id)));
        continue;
      }
      // An unreachable server fails the whole scan, as a text-only scan does, instead of
      // listing every image as unable to assess.
      if (images.length === 0 || serverUnreachable(error)) throw error;
      outcome.textError = friendlyApiError(error);
      break;
    }
  }

  // A single 10 MiB image can take over 13 MiB in JSON. Send images individually so that a
  // rejected item or an oversized request cannot discard the other image and text results.
  const imageDigests = new Set<string>();
  for (const image of images) {
    signal.throwIfAborted();
    const itemId = crypto.randomUUID();
    let download: Awaited<ReturnType<typeof downloadImage>>;
    try {
      download = await downloadImage(image.url, signal);
    } catch (error) {
      signal.throwIfAborted();
      outcome.images.set(itemId, { alt: image.alt });
      outcome.skipped.push({
        item_id: itemId,
        domMarkerId: image.id,
        type: "image",
        explanation: error instanceof Error ? error.message : "Image download failed.",
      });
      continue;
    }

    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", download.bytes));
    signal.throwIfAborted();
    const digest = encodeImage(hash);
    if (imageDigests.has(digest)) continue;
    imageDigests.add(digest);

    outcome.images.set(itemId, { alt: image.alt });
    outcome.domMarkers.set(itemId, image.id);
    let explanation: string;
    try {
      const uploadSignal = AbortSignal.any([signal, AbortSignal.timeout(20_000)]);
      const response = await send(
        [{
          item_id: itemId,
          type: "image",
          mime_type: download.mimeType,
          image_base64: encodeImage(download.bytes),
        }],
        uploadSignal,
      );
      const result = response.results.find((item) => item.item_id === itemId && item.type === "image");
      if (result) {
        outcome.results.push(result);
        const thumbnail = await makeImageThumbnail(download.bytes, download.mimeType);
        signal.throwIfAborted();
        outcome.images.set(itemId, { alt: image.alt, thumbnail });
        continue;
      }
      explanation = "The analysis service did not return a result for this image.";
    } catch (error) {
      signal.throwIfAborted();
      if (serverUnreachable(error)) throw error;
      if (error instanceof ApiError && error.code === "no_analyzable_items") {
        explanation = "The service could not read this image. It may exceed the supported dimensions or be damaged.";
      } else if (error instanceof DOMException && error.name === "TimeoutError") {
        explanation = "The image analysis request timed out.";
      } else {
        explanation = friendlyApiError(error);
      }
    }

    outcome.skipped.push({ item_id: itemId, domMarkerId: image.id, type: "image", explanation });
  }

  return outcome;
}
