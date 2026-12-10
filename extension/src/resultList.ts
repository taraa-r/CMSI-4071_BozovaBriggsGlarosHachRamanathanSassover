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

/**
 * Map each item to its position on the page, for sortRealEyeItems.
 *
 * @param pageOrder The marker ids of the scanned elements, in page order (getMarkedElementOrder).
 * @param domMarkers item_id -> marker id, for items with a server result.
 * @param skipped Items without a result (each carries its own marker id).
 * @returns item_id -> position (0 is first on the page). Items whose element wasn't found are left out.
 */
export function getPagePositions(
  pageOrder: string[],
  domMarkers: Map<string, string>,
  skipped: SkippedDisplayItem[],
): Map<string, number> {
  const markerPositions = new Map(pageOrder.map((markerId, index) => [markerId, index]));
  const positions = new Map<string, number>();
  const markers: Array<[string, string]> = [
    ...domMarkers,
    ...skipped.map((item): [string, string] => [item.item_id, item.domMarkerId]),
  ];
  // Give each item the page position of its marker, if the page still has it.
  for (const [itemId, markerId] of markers) {
    const position = markerPositions.get(markerId);
    if (position !== undefined) positions.set(itemId, position);
  }
  return positions;
}

/**
 * Order results for display: Strong AI indicators, Possible AI, no AI signs, unable to analyze,
 * then skipped. Within each group, text and images are listed in the order they appear on the
 * page; items with no known position keep their scan order, after the others.
 *
 * @param classified Items with a server result.
 * @param skipped Items without a result.
 * @param positions item_id -> position on the page (getPagePositions).
 * @returns The items in display order.
 */
export function sortRealEyeItems<T extends SortableClassificationResult>(
  classified: T[],
  skipped: SkippedDisplayItem[],
  positions: Map<string, number> = new Map(),
): Array<{ kind: "classified"; result: T } | { kind: "skipped"; item: SkippedDisplayItem }> {
  const positionOf = (itemId: string) => positions.get(itemId) ?? Number.POSITIVE_INFINITY;
  // Sorting is stable, so items in the same group with the same position keep their scan order.
  const byPage = (a: { item_id: string }, b: { item_id: string }) => {
    const difference = positionOf(a.item_id) - positionOf(b.item_id);
    return Number.isNaN(difference) ? 0 : difference;
  };
  const sorted = [...classified].sort(
    (a, b) => RESULT_STATUS[getResultStatus(a)].priority - RESULT_STATUS[getResultStatus(b)].priority || byPage(a, b),
  );
  // Without positions, skipped images still come before skipped text, as before.
  const skippedInOrder = [
    ...skipped.filter((item) => item.type === "image"),
    ...skipped.filter((item) => item.type !== "image"),
  ].sort(byPage);
  return [
    ...sorted.map((result) => ({ kind: "classified" as const, result })),
    ...skippedInOrder.map((item) => ({ kind: "skipped" as const, item })),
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
      return [
        {
          item_id: result.item_id,
          domMarkerId,
          appearance: RESULT_STATUS[getResultStatus(result)],
          explanation: result.explanation ?? "",
        },
      ];
    });
}
