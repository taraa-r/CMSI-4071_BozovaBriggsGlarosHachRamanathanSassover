// Types shared by Popup.tsx and the views in src/views.

import type { ItemResult } from "./api";
import type { SkippedDisplayItem } from "./resultList";

export type ScanMode = "screen" | "selected";

/** Where the popup is in a scan. */
export type Status =
  | { kind: "idle" }
  | { kind: "scanning" }
  | {
      kind: "done";
      results: ItemResult[];
      skipped: SkippedDisplayItem[];
      // item_id -> the text that was scanned
      texts: Map<string, string>;
      // item_id -> the data-realeye-element-id of its element on the page
      domMarkers: Map<string, string>;
    }
  | { kind: "error"; message: string };

export type DoneStatus = Extract<Status, { kind: "done" }>;
