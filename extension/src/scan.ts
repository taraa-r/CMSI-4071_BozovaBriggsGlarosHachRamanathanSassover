// The steps of a scan that don't touch the popup's React state: find the active tab, run the
// extractor inside the page, and send the text to the server in batches. Popup.tsx calls these
// from startScan and keeps track of which scan is current.

import { analyze, type ItemResult } from "./api";
import { extractSelectedTextBlocks, extractVisibleTextBlocks, type ExtractedTextBlock } from "./extract";
import type { ScanMode } from "./popupTypes";
import type { SkippedDisplayItem } from "./resultList";

/** Most items the server accepts in one request (docs/api-contract.md). */
export const MAX_ITEMS_PER_REQUEST = 10;

/** A text block found in the page, with every field filled in. */
export interface ScanBlock {
  id: string;
  text: string;
  selector: string;
  skipped?: boolean;
  skipExplanation?: string;
}

/** Everything a finished scan shows: the server's results and the skipped blocks. */
export interface ScanOutcome {
  results: ItemResult[];
  skipped: SkippedDisplayItem[];
  // item_id -> the text that was scanned
  texts: Map<string, string>;
  // item_id -> the data-realeye-element-id of its element on the page
  domMarkers: Map<string, string>;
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
 * @returns The blocks the extractor returned (older extractors returned plain strings).
 * @throws Error when Chrome does not allow scripts on the page (for example chrome:// pages).
 */
export async function extractBlocks(tabId: number, mode: ScanMode): Promise<Array<ExtractedTextBlock | string>> {
  const extractionFunction = (mode === "screen" ? extractVisibleTextBlocks : extractSelectedTextBlocks) as (
    ...args: unknown[]
  ) => unknown;
  try {
    const [injection] = await chrome.scripting.executeScript({
      target: { tabId },
      func: extractionFunction,
    });
    return (injection.result ?? []) as Array<ExtractedTextBlock | string>;
  } catch {
    throw new Error("Chrome does not allow RealEye to scan this page.");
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
export function noTextMessage(mode: ScanMode): string {
  return mode === "screen"
    ? "No eligible visible text was found in the current viewport. Scroll to the article content and try again."
    : "No text was selected on this page. Select webpage text and try again.";
}

/**
 * Send the blocks to the server and collect the results.
 *
 * Skipped blocks (too short or too long) are not sent; they are returned as skipped items. The
 * rest go to the server in batches of MAX_ITEMS_PER_REQUEST, all with the same scan_id. If the
 * scan stops being current (cancelled or replaced), no more batches are sent.
 *
 * @param blocks The blocks found in the page.
 * @param pageUrl The page's address, sent with each request.
 * @param isCurrentScan Returns false once this scan has been cancelled or replaced.
 * @returns The results and skipped items. After a cancellation the results are incomplete.
 * @throws ApiError when a request fails (see api.ts).
 */
export async function analyzeBlocks(
  blocks: ScanBlock[],
  pageUrl: string,
  isCurrentScan: () => boolean,
): Promise<ScanOutcome> {
  const scanId = crypto.randomUUID();
  const outcome: ScanOutcome = { results: [], skipped: [], texts: new Map(), domMarkers: new Map() };
  const validBlocks = blocks.filter((block) => !block.skipped);

  // List the skipped blocks; they are shown in the results but never sent.
  for (const block of blocks) {
    if (!block.skipped) continue;
    const itemId = crypto.randomUUID();
    outcome.texts.set(itemId, block.text);
    outcome.skipped.push({
      item_id: itemId,
      domMarkerId: block.id,
      text: block.text,
      explanation: block.skipExplanation ?? "Unable to analyze",
    });
  }

  // Send the valid blocks one batch at a time, stopping early if the scan is no longer current.
  for (let index = 0; index < validBlocks.length && isCurrentScan(); index += MAX_ITEMS_PER_REQUEST) {
    const batch = validBlocks.slice(index, index + MAX_ITEMS_PER_REQUEST);
    const items = batch.map((block) => {
      const itemId = crypto.randomUUID();
      outcome.texts.set(itemId, block.text);
      outcome.domMarkers.set(itemId, block.id);
      return { item_id: itemId, type: "text" as const, text: block.text };
    });

    const response = await analyze({
      scan_id: scanId,
      page_url: pageUrl,
      scan_time: new Date().toISOString(),
      items,
    });

    outcome.results.push(...response.results);
  }

  return outcome;
}
