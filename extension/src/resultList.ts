// Popup-side helpers for the results list: ordering, paging, and which items to highlight on the page.
// (The functions that run inside the webpage are in extract.ts.)

import type { ItemResult } from "./api.ts";
import { getResultStatus, RESULT_STATUS } from "./resultStatus.ts";

/** The part of a server result (ItemResult in api.ts) these helpers need. */
export type SortableClassificationResult = Pick<ItemResult, "item_id" | "overall_state"> &
  Partial<Pick<ItemResult, "type" | "classifier">>;

/** An item for which no server result is available. */
export type SkippedDisplayItem = {
  item_id: string;
  domMarkerId: string;
  explanation: string;
} & ({ type?: "text"; text: string } | { type: "image" });

/** Order results for display: Possible AI first, then no AI signs, then unable to analyze, then skipped. */
export function sortRealEyeItems<T extends SortableClassificationResult>(
  classified: T[],
  skipped: SkippedDisplayItem[],
): Array<{ kind: "classified"; result: T } | { kind: "skipped"; item: SkippedDisplayItem }> {
  const sorted = [...classified].sort((a, b) =>
    RESULT_STATUS[getResultStatus(a)].priority - RESULT_STATUS[getResultStatus(b)].priority,
  );
  return [
    ...sorted.map((result) => ({ kind: "classified" as const, result })),
    ...skipped.filter((item) => item.type === "image").map((item) => ({ kind: "skipped" as const, item })),
    ...skipped.filter((item) => item.type !== "image").map((item) => ({ kind: "skipped" as const, item })),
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
) {
  const pageItems = paginateRealEyeItems(orderedEntries, page).items;
  return pageItems
    .filter(
      (entry): entry is { kind: "classified"; result: SortableClassificationResult & { explanation?: string } } =>
        entry.kind === "classified",
    )
    .filter((entry) => entry.result.overall_state === "warning")
    .flatMap(({ result }) => {
      const domMarkerId = domMarkers.get(result.item_id);
      if (!domMarkerId) return [];
      return [{
        item_id: result.item_id,
        domMarkerId,
        appearance: RESULT_STATUS[getResultStatus(result)],
        explanation: result.explanation ?? "",
      }];
    });
}
