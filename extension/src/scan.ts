// The steps of a scan that don't touch the popup's React state: find the active tab, run the
// extractors inside the page, and send eligible items to the server.

import { analyze, ApiError, friendlyApiError, type AnalyzeItem, type AnalyzeResponse, type ItemResult } from "./api.ts";
import {
  extractSelectedTextBlocks,
  extractVisibleTextBlocks,
  getMarkedElementOrder,
  type ExtractedTextBlock,
} from "./extract.ts";
import { discoverImages, type ImageCandidate } from "./imageDiscovery.ts";
import { DAMAGED_IMAGE_MESSAGE, downloadImage, encodeImage, makeImageThumbnail } from "./imageDownload.ts";
import type { ScanMode } from "./popupTypes";
import type { SkippedDisplayItem } from "./resultList";

/** Most items the server accepts in one request (docs/api-contract.md). */
export const MAX_ITEMS_PER_REQUEST = 10;
/** Most images one scan checks; any more on the page are left out. */
export const MAX_IMAGES_PER_SCAN = 15;
/** Most text and image items one scan sends for analysis. Skipped items don't count. */
export const MAX_ITEMS_PER_SCAN = 100;
/** How long one image upload may take before it is given up as timed out. */
const IMAGE_UPLOAD_TIMEOUT_MS = 20_000;
/** Whether a scan checks text only, or text and images (the user opted in for this scan). */
export type ScanChoice = "text" | "text_and_images";
/** A scan failed because of the page (not allowed, nothing found); its message is shown as is. */
export class ScanPageError extends Error {}

/** A text block found in the page, with every field filled in. */
export interface ScanBlock {
  id: string;
  text: string;
  selector: string;
  skipped?: boolean;
  skipExplanation?: string;
}

/** What the results list shows for an image: its description and a small preview. */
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
  // True when the page had more than MAX_IMAGES_PER_SCAN images to check, so only the first
  // MAX_IMAGES_PER_SCAN were checked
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
 * @param choice Whether the scan included images.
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
 *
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
 *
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

/**
 * Scan the page in a tab: extract its text, find its images if the user opted in, and send them
 * to the server. Only this opt-in path runs image discovery and downloads images.
 *
 * Side effect: marks the scanned elements in the page with data-realeye-element-id.
 *
 * @param tab The tab to scan.
 * @param mode Whether to scan what's on screen or what's selected.
 * @param choice Whether to check text only, or text and images.
 * @param signal Cancels the scan.
 * @returns The scan's results and what the popup needs to show them.
 * @throws ScanPageError when the page can't be scanned or has nothing to check; the API's errors
 *   when the server can't be reached or a text-only scan fails; an AbortError when cancelled.
 */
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

  const found =
    choice === "text_and_images"
      ? await findImages(tab.id, extracted.documentId, mode)
      : { images: [], imageLimitReached: false };

  signal.throwIfAborted();
  if (blocks.length === 0 && found.images.length === 0) throw new ScanPageError(noContentMessage(mode, choice));
  const outcome = await analyzeContent(blocks, found.images, tab.url, signal);
  if (found.imageLimitReached) outcome.imageLimitReached = true;
  outcome.pageOrder = await readPageOrder(tab.id, extracted.documentId);
  return outcome;
}

/**
 * Find the images to check in the page (imageDiscovery.ts), up to MAX_IMAGES_PER_SCAN.
 *
 * @param tabId The scanned tab.
 * @param documentId The document the text came from, so images come from the same one.
 * @param mode Whether to look on screen or in the selection.
 * @returns The images, in page order, and whether the page had more than the limit.
 * @throws ScanPageError when Chrome can't read images on the page.
 */
async function findImages(
  tabId: number,
  documentId: string | undefined,
  mode: ScanMode,
): Promise<{ images: ImageCandidate[]; imageLimitReached: boolean }> {
  try {
    const [injection] = await chrome.scripting.executeScript({
      target: documentId ? { tabId, documentIds: [documentId] } : { tabId },
      func: discoverImages,
      // Ask for one more than the limit, to tell whether any images are left out.
      args: [mode, MAX_IMAGES_PER_SCAN + 1] as [ScanMode, number],
    });
    const found = injection.result ?? [];
    return { images: found.slice(0, MAX_IMAGES_PER_SCAN), imageLimitReached: found.length > MAX_IMAGES_PER_SCAN };
  } catch {
    throw new ScanPageError("RealEye couldn’t read images on this page. You can try a text scan.");
  }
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

/** Sends items to the server as part of this scan; requestSignal cancels just this request. */
type SendItems = (items: AnalyzeItem[], requestSignal?: AbortSignal) => Promise<AnalyzeResponse>;

/**
 * Send a scan's text and images to the server and collect what the results list shows.
 *
 * @param blocks The page's text blocks, in page order.
 * @param images The images to check, in page order.
 * @param pageUrl The scanned page's address.
 * @param signal Cancels the scan.
 * @returns The outcome, without pageOrder (scanPage reads it afterwards).
 * @throws When the server can't be reached, when text fails in a text-only scan, or an AbortError
 *   when cancelled.
 */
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
  const send: SendItems = (items, requestSignal = signal) => analyze({ ...scan, items }, requestSignal);

  // Images keep their own limit; text gets the rest of the scan's items, in page order.
  const textItems = queueTextItems(blocks, Math.max(0, MAX_ITEMS_PER_SCAN - images.length), outcome);
  await sendTextBatches(textItems, images.length > 0, send, signal, outcome);

  // A single 10 MiB image can take over 13 MiB in JSON. Send images individually so that a
  // rejected item or an oversized request cannot discard the other image and text results.
  const imageDigests = new Set<string>();
  // One image at a time, in page order.
  for (const image of images) {
    await checkImage(image, imageDigests, send, signal, outcome);
  }

  return outcome;
}

/**
 * Give each text block an item id and decide which ones to send.
 *
 * Side effect: records every block's text in outcome.texts, skipped blocks in outcome.skipped,
 * blocks past the limit in outcome.uncheckedCount, and the page marker of each text to send in
 * outcome.domMarkers.
 *
 * @param blocks The page's text blocks, in page order.
 * @param textCap Most texts to send.
 * @param outcome The scan outcome being built.
 * @returns The text items to send, in page order.
 */
function queueTextItems(blocks: ScanBlock[], textCap: number, outcome: ScanOutcome): AnalyzeItem[] {
  const textItems: AnalyzeItem[] = [];

  // Skipped blocks are listed as skipped; blocks past the limit are only counted.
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

  return textItems;
}

/**
 * Send the texts to the server in batches of MAX_ITEMS_PER_REQUEST.
 *
 * Side effect: adds each batch's results to outcome.results. If a batch fails in a scan with
 * images, sets outcome.textError and stops sending text, so the image results can still be shown.
 *
 * @param textItems The texts to send, in page order.
 * @param hasImages Whether the scan also checks images.
 * @param send Sends one request.
 * @param signal Cancels the scan.
 * @param outcome The scan outcome being built.
 * @throws The request's error when the server can't be reached or the scan has no images; an
 *   AbortError when cancelled.
 */
async function sendTextBatches(
  textItems: AnalyzeItem[],
  hasImages: boolean,
  send: SendItems,
  signal: AbortSignal,
  outcome: ScanOutcome,
): Promise<void> {
  // One request per batch, until the texts run out or a batch fails.
  for (let index = 0; index < textItems.length && outcome.textError === undefined; index += MAX_ITEMS_PER_REQUEST) {
    const batch = textItems.slice(index, index + MAX_ITEMS_PER_REQUEST);
    try {
      const response = await send(batch);
      outcome.results.push(...response.results);
    } catch (error) {
      signal.throwIfAborted();
      if (error instanceof ApiError && error.code === "no_analyzable_items") {
        // The server rejects a batch in which no text could be analyzed because none of it is
        // English. Show each of its texts as unable to analyze and go on with the next batch.
        outcome.results.push(...batch.map((item) => unanalyzedText(item.item_id)));
      } else if (!hasImages || serverUnreachable(error)) {
        // An unreachable server fails the whole scan, as a text-only scan does, instead of
        // listing every image as unable to assess.
        throw error;
      } else {
        outcome.textError = friendlyApiError(error);
      }
    }
  }
}

/**
 * Download one image and, unless it repeats an image already checked, send it to the server.
 *
 * Side effect: adds the image's preview to outcome.images and either its result to
 * outcome.results (with its page marker in outcome.domMarkers) or a skipped card to
 * outcome.skipped; adds its digest to imageDigests.
 *
 * @param image The image to check.
 * @param imageDigests SHA-256 digests of the images already checked in this scan.
 * @param send Sends one request.
 * @param signal Cancels the scan.
 * @param outcome The scan outcome being built.
 * @throws The request's error when the server can't be reached; an AbortError when cancelled.
 */
async function checkImage(
  image: ImageCandidate,
  imageDigests: Set<string>,
  send: SendItems,
  signal: AbortSignal,
  outcome: ScanOutcome,
): Promise<void> {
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
    return;
  }

  // The same file can appear more than once on a page; check it only once.
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", download.bytes));
  signal.throwIfAborted();
  const digest = encodeImage(hash);
  if (imageDigests.has(digest)) return;
  imageDigests.add(digest);

  outcome.images.set(itemId, { alt: image.alt });
  outcome.domMarkers.set(itemId, image.id);
  const result = await uploadImage(itemId, download, send, signal);
  if (typeof result === "string") {
    outcome.skipped.push({ item_id: itemId, domMarkerId: image.id, type: "image", explanation: result });
  } else {
    outcome.results.push(result);
    const thumbnail = await makeImageThumbnail(download.bytes, download.mimeType);
    signal.throwIfAborted();
    outcome.images.set(itemId, { alt: image.alt, thumbnail });
  }
}

/**
 * Send one downloaded image to the server.
 *
 * @param itemId The image's item id.
 * @param download The image file and its type.
 * @param send Sends one request.
 * @param signal Cancels the scan.
 * @returns The image's result, or the explanation for its skipped card if there is none.
 * @throws The request's error when the server can't be reached; an AbortError when cancelled.
 */
async function uploadImage(
  itemId: string,
  download: Awaited<ReturnType<typeof downloadImage>>,
  send: SendItems,
  signal: AbortSignal,
): Promise<ItemResult | string> {
  try {
    const uploadSignal = AbortSignal.any([signal, AbortSignal.timeout(IMAGE_UPLOAD_TIMEOUT_MS)]);
    const response = await send(
      [{ item_id: itemId, type: "image", mime_type: download.mimeType, image_base64: encodeImage(download.bytes) }],
      uploadSignal,
    );
    const result = response.results.find((item) => item.item_id === itemId && item.type === "image");
    return result ?? "The analysis service did not return a result for this image.";
  } catch (error) {
    signal.throwIfAborted();
    if (serverUnreachable(error)) throw error;
    // The size limits are checked before upload, so the server failing to read the file means
    // it's damaged.
    if (error instanceof ApiError && error.code === "no_analyzable_items") return DAMAGED_IMAGE_MESSAGE;
    if (error instanceof DOMException && error.name === "TimeoutError") return "The image analysis request timed out.";
    return friendlyApiError(error);
  }
}
