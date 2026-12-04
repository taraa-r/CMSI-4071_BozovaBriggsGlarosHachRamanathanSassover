// The results view: a summary of the scan, one card per item (15 per page), and paging buttons.

import { useMemo, type Dispatch, type RefObject, type SetStateAction } from "react";
import type { ItemResult } from "../api";
import type { DoneStatus } from "../popupTypes";
import { RESULT_PAGE_SIZE, type SkippedDisplayItem } from "../resultList";
import type { paginateRealEyeItems, sortRealEyeItems } from "../resultList";

const STATE_LABELS: Record<ItemResult["overall_state"], string> = {
  warning: "Possible AI content",
  inconclusive: "No AI signs found",
  unable_to_analyze: "Unable to assess",
};

const EVIDENCE_LABELS: Record<string, string> = {
  classifier: "Model estimate",
  c2pa: "Content credentials",
  synthid: "Digital watermark",
};

// Characters of each item's text shown on its card.
const PREVIEW_CHARS = 120;

// The estimate bar is never drawn narrower than this, so low estimates stay visible.
const MIN_METER_PERCENT = 8;
const MAX_PERCENT = 100;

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

      <ul className="result-list">
        {paginatedResults.items.map((entry) =>
          entry.kind === "skipped" ? (
            <SkippedResultCard key={entry.item.item_id} item={entry.item} texts={status.texts} />
          ) : (
            <ResultCard key={entry.result.item_id} result={entry.result} texts={status.texts} />
          ),
        )}
      </ul>

      {orderedResults.length > RESULT_PAGE_SIZE && (
        <ResultPagination
          totalCount={orderedResults.length}
          paginatedResults={paginatedResults}
          resultPage={resultPage}
          setResultPage={setResultPage}
        />
      )}

      <div className="disclaimer">
        AI detection can be wrong. Missing credentials or watermarks do not prove that a person created this content.
      </div>
      <button type="button" className="secondary-button" onClick={onClose}>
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
    };

    return {
      ...counts,
      hasWarnings: counts.warning > 0,
    };
  }, [status]);

  return (
    <section className="summary-card">
      <div className="summary-title">
        <span className={`summary-dot ${summary.hasWarnings ? "warning" : ""}`} aria-hidden="true" />
        <h3 ref={headingRef} tabIndex={-1}>
          {summary.hasWarnings ? "Possible AI content detected" : "No strong signal detected"}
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
          <strong>{summary.skipped}</strong>
          <span>Skipped</span>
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
      {preview && <p className="snippet">“{preview.slice(0, PREVIEW_CHARS)}”</p>}
      <div className="meta">
        <span className="tag neutral">{item.explanation}</span>
      </div>
    </li>
  );
}

/**
 * Render the card for one server result: its label, model estimate, and which signals triggered.
 *
 * @param props.result The server's result.
 * @param props.texts item_id -> scanned text.
 * @returns The list item.
 */
function ResultCard({ result, texts }: { result: ItemResult; texts: Map<string, string> }) {
  const preview = previewText(texts, result.item_id);
  const estimate = result.classifier.estimate != null ? Math.round(result.classifier.estimate * MAX_PERCENT) : null;
  const signalSummary =
    result.warning_evidence.length > 0
      ? result.warning_evidence.map((signal) => EVIDENCE_LABELS[signal] ?? signal).join(" · ")
      : "No signal triggered";

  return (
    <li className="result-card">
      <div className="result-top">
        <span className={`badge ${result.overall_state}`}>{STATE_LABELS[result.overall_state]}</span>
        {estimate != null && <span className="confidence">Model estimate: {estimate}%</span>}
      </div>
      {preview && <p className="snippet">“{preview.slice(0, PREVIEW_CHARS)}”</p>}
      {estimate != null && (
        <div className={`meter ${result.overall_state === "warning" ? "warning" : ""}`}>
          <span style={{ width: `${Math.min(MAX_PERCENT, Math.max(MIN_METER_PERCENT, estimate))}%` }} />
        </div>
      )}
      <div className="meta">
        <span className={`tag ${result.overall_state === "warning" ? "warning" : "neutral"}`}>{signalSummary}</span>
      </div>
      {result.overall_state !== "unable_to_analyze" && <p className="caveat">Estimate only. May be inaccurate.</p>}
    </li>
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
        className="pagination-button"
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
        className="pagination-button"
        disabled={resultPage >= paginatedResults.totalPages - 1}
        onClick={() => setResultPage((page) => Math.min(paginatedResults.totalPages - 1, page + 1))}
      >
        Next
      </button>
    </nav>
  );
}
