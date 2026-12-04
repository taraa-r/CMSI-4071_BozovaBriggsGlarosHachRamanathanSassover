// Popup-side helpers for the results list: ordering, paging, and which items to highlight on the page.
// (The functions that run inside the webpage are in extract.ts.)

/** The part of a server result (ItemResult in api.ts) these helpers need. */
export interface SortableClassificationResult {
  item_id: string;
  overall_state: "warning" | "inconclusive" | "unable_to_analyze";
}

/** A text block that was not sent to the server because of its length. */
export interface SkippedDisplayItem {
  item_id: string;
  domMarkerId: string;
  text: string;
  explanation: string;
}

/** Order results for display: Possible AI first, then no AI signs, then unable to analyze, then skipped. */
export function sortRealEyeItems<T extends SortableClassificationResult>(
  classified: T[],
  skipped: SkippedDisplayItem[],
): Array<{ kind: "classified"; result: T } | { kind: "skipped"; item: SkippedDisplayItem }> {
  const warning = classified.filter((result) => result.overall_state === "warning");
  const human = classified.filter((result) => result.overall_state === "inconclusive");
  const unable = classified.filter((result) => result.overall_state === "unable_to_analyze");

  return [
    ...warning.map((result) => ({ kind: "classified" as const, result })),
    ...human.map((result) => ({ kind: "classified" as const, result })),
    ...unable.map((result) => ({ kind: "classified" as const, result })),
    ...skipped.map((item) => ({ kind: "skipped" as const, item })),
  ];
}

/** Results shown per page in the popup. */
export const RESULT_PAGE_SIZE = 15;

/** Return one page of items plus its range (start, end) and the page count. Out-of-range pages are clamped. */
export function paginateRealEyeItems<T>(
  items: T[],
  page: number,
): { items: T[]; start: number; end: number; totalPages: number } {
  const safePage = Number.isFinite(page) ? Math.max(0, Math.floor(page)) : 0;
  const totalPages = Math.max(1, Math.ceil(items.length / RESULT_PAGE_SIZE));
  const currentPage = Math.min(safePage, totalPages - 1);
  const start = currentPage * RESULT_PAGE_SIZE;
  const end = Math.min(start + RESULT_PAGE_SIZE, items.length);
  return { items: items.slice(start, end), start, end, totalPages };
}

/** The warnings on the given results page, in the form applyRealEyeHighlights (extract.ts) takes. */
export function getPageHighlightPayload(
  orderedEntries: Array<
    | { kind: "classified"; result: SortableClassificationResult & { explanation?: string } }
    | { kind: "skipped"; item: SkippedDisplayItem }
  >,
  domMarkers: Map<string, string>,
  page: number,
): Array<{ item_id: string; domMarkerId: string; overall_state: string; explanation: string }> {
  const pageItems = paginateRealEyeItems(orderedEntries, page).items;
  return pageItems
    .filter(
      (entry): entry is { kind: "classified"; result: SortableClassificationResult & { explanation?: string } } =>
        entry.kind === "classified",
    )
    .filter((entry) => entry.result.overall_state === "warning")
    .map((entry) => ({
      item_id: entry.result.item_id,
      domMarkerId: domMarkers.get(entry.result.item_id) ?? entry.result.item_id,
      overall_state: entry.result.overall_state,
      explanation: entry.result.explanation ?? "",
    }));
}

/** True if this scan is still the latest one. Results of a cancelled or replaced scan are ignored. */
export function isActiveScanToken(activeToken: number, scanToken: number): boolean {
  return activeToken === scanToken;
}
