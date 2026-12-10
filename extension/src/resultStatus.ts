// How each kind of result looks (label, icon, colors) and the text helpers the result cards use.

import type { ItemResult } from "./api.ts";

// The backend decides which items trigger a warning. This provisional red tier applies only to
// the calibrated text model: the image model has no tested stronger cutoff and more false
// positives on modern photos (ml/image/FINAL_TEST_RESULTS.md), so image warnings stay yellow.
export const STRONG_TEXT_THRESHOLD = 0.88;

// color is the badge and label text color; meterColor fills the estimate bar and draws the
// webpage highlight outline. They differ only for "possible": the bar and outline use a brighter
// warning yellow, while the text stays dark enough to read on its light yellow background.
export const RESULT_STATUS = {
  strong: {
    label: "Strong AI indicators",
    icon: "▲",
    color: "#a32332",
    meterColor: "#a32332",
    background: "#ffe8eb",
    priority: 0,
  },
  possible: {
    label: "Possible AI-generated content",
    icon: "!",
    color: "#755000",
    meterColor: "#c79200",
    background: "#fff3c4",
    priority: 1,
  },
  inconclusive: {
    label: "No AI signs found",
    icon: "✓",
    color: "#17623b",
    meterColor: "#17623b",
    background: "#e5f6eb",
    priority: 2,
  },
  unable_to_analyze: {
    label: "Unable to assess",
    icon: "?",
    color: "#44556a",
    meterColor: "#44556a",
    background: "#edf0f3",
    priority: 3,
  },
} as const;

export type ResultStatus = keyof typeof RESULT_STATUS;

/**
 * Decide which status a result's card shows. The server's state is used as is, except that a
 * text warning whose model estimate is at least STRONG_TEXT_THRESHOLD is shown as "strong" (red).
 *
 * @param result The result, or the parts of it needed here.
 * @returns "strong", "possible", "inconclusive" or "unable_to_analyze".
 */
export function getResultStatus(
  result: Pick<ItemResult, "overall_state"> & Partial<Pick<ItemResult, "type" | "classifier">>,
): ResultStatus {
  if (result.overall_state !== "warning") return result.overall_state;
  const estimate = result.classifier?.estimate;
  return result.type === "text" &&
    result.classifier?.status === "completed" &&
    estimate != null &&
    estimate >= STRONG_TEXT_THRESHOLD
    ? "strong"
    : "possible";
}

// The server's estimate sentence, e.g. "The model estimate (42%) is below the AI cutoff (62%)."
const ESTIMATE_SENTENCE = /^The model estimate \(\d+%\) is (?:at or above|below) the AI cutoff \(\d+%\)\.\s*/;

/** Shown above the results when the image model couldn't score the scan's images. */
export const IMAGE_MODEL_UNAVAILABLE_MESSAGE =
  "The RealEye server's image model isn't available, so images were checked only for Content Credentials. Restart the server, and check that it can reach Hugging Face.";

/**
 * Whether the image model failed to score any image in the scan. The server gives an image
 * classifier "error" when the model isn't loaded or fails while scoring.
 * @param results The scan's results.
 * @returns True if at least one image has an image model error.
 */
export function imageModelUnavailable(results: Pick<ItemResult, "type" | "classifier">[]): boolean {
  return results.some((result) => result.type === "image" && result.classifier.status === "error");
}

/**
 * Shorten text for a result card, ending with an ellipsis when anything was cut.
 * @param text The text to shorten.
 * @param maxChars The most characters to keep, including the ellipsis.
 * @returns The text, or its start followed by "…".
 */
export function shorten(text: string, maxChars: number): string {
  return text.length <= maxChars ? text : `${text.slice(0, maxChars - 1).trimEnd()}…`;
}

/**
 * The explanation shown on a popup result card. Image cards leave out the estimate sentence because
 * the bar above already shows the estimate; the page's explanation box still shows it.
 * @param explanation The server's explanation for the item.
 * @param isImage Whether the item is an image.
 * @returns The text to show on the card.
 */
export function cardExplanation(explanation: string, isImage: boolean): string {
  return isImage ? explanation.replace(ESTIMATE_SENTENCE, "") : explanation;
}
