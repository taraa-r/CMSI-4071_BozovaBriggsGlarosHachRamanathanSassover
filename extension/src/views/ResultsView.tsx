// The results view: a summary of the scan, one card per item (15 per page), and paging buttons.

import { useEffect, useMemo, useState, type Dispatch, type RefObject, type SetStateAction } from "react";
import type { ItemResult } from "../api";
import type { DoneStatus } from "../popupTypes";
import { MAX_IMAGES_PER_SCAN, MAX_ITEMS_PER_SCAN, UNANALYZED_TEXT_EXPLANATION, type ImagePreview } from "../scan";
import { RESULT_PAGE_SIZE, type SkippedDisplayItem } from "../resultList";
import type { paginateRealEyeItems, sortRealEyeItems } from "../resultList";
import {
  cardExplanation,
  getResultStatus,
  IMAGE_MODEL_UNAVAILABLE_MESSAGE,
  imageModelUnavailable,
  RESULT_STATUS,
  shorten,
  type ResultStatus,
} from "../resultStatus";
import RealEyeMark from "./RealEyeMark";

// What each warning signal is called under a card's estimate bar.
const EVIDENCE_LABELS: Record<string, string> = {
  classifier: "Model estimate",
  c2pa: "Content credentials",
};

// Characters of each item's text shown on its card.
const PREVIEW_CHARS = 120;

// The estimate bar is never drawn narrower than this, so low estimates stay visible.
const MIN_METER_PERCENT = 8;
const MAX_PERCENT = 100;
// An estimate (0 to 1) in hundredths of a percent, so it can be rounded down to two decimals.
const HUNDREDTHS_OF_A_PERCENT = 10_000;
// Size of the RealEye mark on a notice, in pixels.
const NOTICE_ICON_SIZE = 24;

type OrderedEntry = ReturnType<typeof sortRealEyeItems<ItemResult>>[number];
type ResultPage = ReturnType<typeof paginateRealEyeItems<OrderedEntry>>;

interface Props {
  status: DoneStatus;
  // All results in display order (sortRealEyeItems), and the current page of them.
  orderedResults: OrderedEntry[];
  paginatedResults: ResultPage;
  resultPage: number;
  setResultPage: Dispatch<SetStateAction<number>>;
  headingRef: RefObject<HTMLHeadingElement>;
  onClose: () => void;
}

/**
 * Render the results of a finished scan.
 *
 * @param props.status The finished scan.
 * @param props.orderedResults All results in display order.
 * @param props.paginatedResults The page of results on screen.
 * @param props.resultPage The page number (from 0).
 * @param props.setResultPage Changes the page.
 * @param props.headingRef Gets the summary heading, which Popup focuses.
 * @param props.onClose Called when "Close" is clicked.
 * @returns The results view.
 */
export default function ResultsView({
  status,
  orderedResults,
  paginatedResults,
  resultPage,
  setResultPage,
  headingRef,
  onClose,
}: Props) {
  return (
    <div className="results-wrap">
      <SummaryCard status={status} headingRef={headingRef} />
      <ScanNotices status={status} />
      {orderedResults.length === 0 && <p className="microcopy">No results to show.</p>}
      <ul className="result-list">
        {paginatedResults.items.map((entry) => {
          if (entry.kind === "skipped") {
            const item = entry.item;
            return item.type === "image" ? (
              <ResultCard key={item.item_id} image={status.images.get(item.item_id)} explanation={item.explanation} />
            ) : (
              <SkippedResultCard key={item.item_id} item={item} texts={status.texts} />
            );
          }
          const result = entry.result;
          return (
            <ResultCard
              key={result.item_id}
              result={result}
              text={previewText(status.texts, result.item_id)}
              image={status.images.get(result.item_id)}
            />
          );
        })}
      </ul>

      {orderedResults.length > RESULT_PAGE_SIZE && (
        <ResultPagination
          totalCount={orderedResults.length}
          paginatedResults={paginatedResults}
          resultPage={resultPage}
          setResultPage={setResultPage}
        />
      )}

      <div className="disclaimer">Results are estimates and can be wrong.</div>
      <button type="button" className="secondary-button pill-button" onClick={onClose}>
        Close
      </button>
    </div>
  );
}

/**
 * Render the summary card: the headline and the counts of each kind of result.
 *
 * @param props.status The finished scan.
 * @param props.headingRef Gets the headline.
 * @returns The summary card.
 */
function SummaryCard({ status, headingRef }: { status: DoneStatus; headingRef: RefObject<HTMLHeadingElement> }) {
  // Counts for the summary card.
  const summary = useMemo(() => {
    const counts = {
      warning: status.results.filter((result) => result.overall_state === "warning").length,
      inconclusive: status.results.filter((result) => result.overall_state === "inconclusive").length,
      unable: status.results.filter((result) => result.overall_state === "unable_to_analyze").length,
      skipped: status.skipped.length,
      strong: status.results.some((result) => getResultStatus(result) === "strong"),
    };

    return {
      ...counts,
      hasWarnings: counts.warning > 0,
    };
  }, [status]);

  return (
    <section className="summary-card">
      <div className="summary-title">
        <h3 ref={headingRef} tabIndex={-1}>
          {summary.strong
            ? RESULT_STATUS.strong.label
            : summary.hasWarnings
              ? RESULT_STATUS.possible.label
              : "Scan results"}
        </h3>
      </div>
      <div className="summary-grid">
        <div className="summary-stat">
          <strong>{status.results.length + status.skipped.length}</strong>
          <span>Items</span>
        </div>
        <div className="summary-stat">
          <strong>{summary.warning}</strong>
          <span>Possible AI</span>
        </div>
        <div className="summary-stat">
          <strong>{summary.inconclusive}</strong>
          <span>No AI signs</span>
        </div>
        <div className="summary-stat">
          <strong>{summary.skipped + summary.unable}</strong>
          <span>Not checked</span>
        </div>
      </div>
    </section>
  );
}

/**
 * The start of an item's text, with whitespace collapsed, for its card.
 *
 * @param texts item_id -> scanned text.
 * @param itemId The item.
 * @returns The text on one line, or "" if it is unknown.
 */
function previewText(texts: Map<string, string>, itemId: string): string {
  return texts.get(itemId)?.trim().replace(/\s+/g, " ") ?? "";
}

/**
 * Render the red notices for parts of the scan that didn't finish or were left out: text that
 * failed, the item and image limits, and a missing image model.
 *
 * @param props.status The finished scan.
 * @returns The notices that apply, in that order (none if the scan was complete).
 */
function ScanNotices({ status }: { status: DoneStatus }) {
  return (
    <>
      {status.textError && <ResultsNotice title="Text scan incomplete" message={status.textError} />}
      {!!status.uncheckedCount && (
        <ResultsNotice
          title="Scan limit reached"
          message={`RealEye checks up to ${MAX_ITEMS_PER_SCAN} items per scan, so ${status.uncheckedCount} more ${
            status.uncheckedCount === 1 ? "paragraph was" : "paragraphs were"
          } not checked. Select a smaller part of the page to check the rest.`}
        />
      )}
      {status.imageLimitReached && (
        <ResultsNotice
          title="Image limit reached"
          message={`RealEye checks up to ${MAX_IMAGES_PER_SCAN} images per scan, so only the first ${MAX_IMAGES_PER_SCAN} images were checked. Select a smaller part of the page to check the rest.`}
        />
      )}
      {imageModelUnavailable(status.results) && (
        <ResultsNotice title="Image scan incomplete" message={IMAGE_MODEL_UNAVAILABLE_MESSAGE} />
      )}
    </>
  );
}

/**
 * Render a red notice above the results for a problem with part of the scan.
 *
 * @param props.title The notice's title, e.g. "Text scan incomplete".
 * @param props.message What went wrong and what to do.
 * @returns The notice.
 */
function ResultsNotice({ title, message }: { title: string; message: string }) {
  return (
    <div className="error-card results-notice" role="status">
      <div className="error-title">
        <RealEyeMark size={NOTICE_ICON_SIZE} />
        <span>{title}</span>
      </div>
      <p>{message}</p>
    </div>
  );
}

/**
 * Render the card for a block that was not sent because of its length.
 *
 * @param props.item The skipped block.
 * @param props.texts item_id -> scanned text.
 * @returns The list item.
 */
function SkippedResultCard({ item, texts }: { item: SkippedDisplayItem; texts: Map<string, string> }) {
  const preview = previewText(texts, item.item_id);
  return (
    <li className="result-card">
      <div className="result-top">
        <span className="badge skipped">Skipped</span>
      </div>
      {preview && <p className="snippet">“{shorten(preview, PREVIEW_CHARS)}”</p>}
      <div className="meta">
        <span className="tag neutral">{item.explanation}</span>
      </div>
    </li>
  );
}

/**
 * Render an image's preview, or "No preview" when there is none or it fails to load.
 *
 * Side effect: makes an object URL for the preview while it is shown, and revokes it after.
 *
 * @param props.image The image's preview and description.
 * @returns The preview.
 */
function ImageThumbnail({ image }: { image?: ImagePreview }) {
  const [url, setUrl] = useState("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!image?.thumbnail) return;
    const objectUrl = URL.createObjectURL(image.thumbnail);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [image?.thumbnail]);

  return url && !failed ? (
    <img className="scan-thumbnail" src={url} alt={image?.alt || "Scanned image"} onError={() => setFailed(true)} />
  ) : (
    <span className="scan-thumbnail thumbnail-placeholder">No preview</span>
  );
}

/**
 * Render a card's status badge, such as "Possible AI", in that status's colors.
 *
 * @param props.state The card's status.
 * @returns The badge.
 */
function StatusBadge({ state }: { state: ResultStatus }) {
  const { icon, label, color, background } = RESULT_STATUS[state];
  return (
    <span className="badge" style={{ color, background, borderColor: color }}>
      <span aria-hidden="true">{icon}</span> {label}
    </span>
  );
}

interface ResultCardProps {
  // The server's result; missing for an image that was skipped before upload.
  result?: ItemResult;
  text?: string;
  image?: ImagePreview;
  explanation?: string;
}

/**
 * Render one item's card: its status, the text or image it is about, the model's estimate bar,
 * what triggered a warning, and an explanation when the item couldn't be assessed.
 *
 * @param props.result The server's result, if any.
 * @param props.text The item's text, for a text item.
 * @param props.image The item's preview, for an image.
 * @param props.explanation Why an image was skipped, when there is no result.
 * @returns The list item.
 */
function ResultCard({ result, text, image, explanation }: ResultCardProps) {
  const state = result ? getResultStatus(result) : "unable_to_analyze";
  const score = result?.classifier.estimate;
  // Round down so a yellow result just below 88% is never displayed as 88%.
  const estimate = score != null ? Math.floor(score * HUNDREDTHS_OF_A_PERCENT) / MAX_PERCENT : null;
  const imageResult = result?.type === "image" || image != null;
  // SynthID has no label: no detector is available to outside apps, so it is never shown.
  const warningEvidence = result?.warning_evidence
    .filter((signal) => signal in EVIDENCE_LABELS)
    .map((signal) => EVIDENCE_LABELS[signal])
    .join(" · ");
  // The caption under the bar: the signals behind a warning, or, on a card with no warning (such as
  // "No AI signs found"), the model whose estimate fills the bar.
  const evidence = warningEvidence || (estimate != null ? EVIDENCE_LABELS.classifier : undefined);
  // Text that isn't English gets a short tag, like the Skipped cards' "Too short to analyze". The
  // reason comes from the server, or from the popup when the server rejected a whole batch.
  const notEnglish =
    !imageResult && (result?.classifier.reason === "language" || result?.explanation === UNANALYZED_TEXT_EXPLANATION);

  return (
    <li className="result-card">
      <div className="result-top">
        <StatusBadge state={state} />
        {estimate != null && <span className="confidence">Model estimate {estimate}%</span>}
      </div>
      {imageResult && <ImageDetails image={image} result={result} hasEstimate={estimate != null} />}
      {text && <p className="snippet">“{shorten(text, PREVIEW_CHARS)}”</p>}
      {estimate != null && (
        <div className="meter" aria-hidden="true">
          <span
            style={{
              width: `${Math.min(MAX_PERCENT, Math.max(MIN_METER_PERCENT, estimate))}%`,
              background: RESULT_STATUS[state].meterColor,
            }}
          />
        </div>
      )}
      {evidence && <p className="result-explanation result-evidence">{evidence}</p>}
      {notEnglish ? (
        <div className="meta">
          <span className="tag neutral">Not in English</span>
        </div>
      ) : (
        (imageResult || state === "unable_to_analyze") && (
          <p className="result-explanation">{cardExplanation(result?.explanation || explanation || "", imageResult)}</p>
        )
      )}
    </li>
  );
}

/**
 * Render an image card's preview and description, and why it has no estimate if it has none.
 *
 * @param props.image The image's preview and description.
 * @param props.result The server's result, if any.
 * @param props.hasEstimate Whether the card shows a model estimate.
 * @returns The image details.
 */
function ImageDetails({
  image,
  result,
  hasEstimate,
}: {
  image?: ImagePreview;
  result?: ItemResult;
  hasEstimate: boolean;
}) {
  return (
    <div className="image-result-preview">
      <ImageThumbnail image={image} />
      <div>
        <strong className="image-result-name">{image?.alt || "Webpage image"}</strong>
        {!hasEstimate && (
          <p className="microcopy">
            {result?.classifier.reason === "size" ? "Image too small for the model." : "Model score unavailable."}
          </p>
        )}
      </div>
    </div>
  );
}

interface PaginationProps {
  totalCount: number;
  paginatedResults: ResultPage;
  resultPage: number;
  setResultPage: Dispatch<SetStateAction<number>>;
}

/**
 * Render the Previous / Next buttons and "Showing x–y of n".
 *
 * @param props.totalCount The number of results in all pages.
 * @param props.paginatedResults The page on screen.
 * @param props.resultPage The page number (from 0).
 * @param props.setResultPage Changes the page.
 * @returns The navigation element.
 */
function ResultPagination({ totalCount, paginatedResults, resultPage, setResultPage }: PaginationProps) {
  return (
    <nav className="pagination" aria-label="Result pages">
      <button
        type="button"
        className="secondary-button pagination-button"
        disabled={resultPage === 0}
        onClick={() => setResultPage((page) => Math.max(0, page - 1))}
      >
        Previous
      </button>
      <span className="pagination-count">
        Showing {paginatedResults.start + 1}–{paginatedResults.end} of {totalCount}
      </span>
      <button
        type="button"
        className="secondary-button pagination-button"
        disabled={resultPage >= paginatedResults.totalPages - 1}
        onClick={() => setResultPage((page) => Math.min(paginatedResults.totalPages - 1, page + 1))}
      >
        Next
      </button>
    </nav>
  );
}
