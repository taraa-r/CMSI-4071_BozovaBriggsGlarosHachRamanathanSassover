import type { ScanOutcome } from "./scan";

export type ScanMode = "screen" | "selected";

/** Where the popup is in a scan. */
export type Status =
  | { kind: "idle" }
  | { kind: "scanning" }
  | ({ kind: "done"; tabId: number } & ScanOutcome)
  | { kind: "error"; message: string };

export type DoneStatus = Extract<Status, { kind: "done" }>;
