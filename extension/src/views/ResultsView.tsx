// The results view: a summary of the scan, one card per item (15 per page), and paging buttons.

import { useMemo, type Dispatch, type RefObject, type SetStateAction } from "react";
import type { ItemResult } from "../api";
import type { DoneStatus } from "../popupTypes";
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

type OrderedEntry = ReturnType<typeof sortRealEyeItems<ItemResult>>[number];

interface Props {
  status: DoneStatus;
  // All results in display order (sortRealEyeItems), and the current page of them.
  orderedResults: OrderedEntry[];
  paginatedResults: ReturnType<typeof paginateRealEyeItems<OrderedEntry>>;
  resultPage: number;
  setResultPage: Dispatch<SetStateAction<number>>;
  headingRef: RefObject<HTMLHeadingElement>;
  onClose: () => void;
}

export default function ResultsView({
  status,
  orderedResults,
  paginatedResults,
  resultPage,
  setResultPage,
  headingRef,
  onClose,
}: Props) {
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
    <div className="results-wrap">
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

      <ul className="result-list">
        {paginatedResults.items.map((entry) => {
          if (entry.kind === "skipped") {
            const preview = status.texts.get(entry.item.item_id)?.trim().replace(/\s+/g, " ") ?? "";
            return (
              <li key={entry.item.item_id} className="result-card">
                <div className="result-top">
                  <span className="badge skipped">Skipped</span>
                </div>
                {preview && <p className="snippet">“{preview.slice(0, 120)}”</p>}
                <div className="meta">
                  <span className="tag neutral">{entry.item.explanation}</span>
                </div>
              </li>
            );
          }

          const result = entry.result;
          const preview = status.texts.get(result.item_id)?.trim().replace(/\s+/g, " ") ?? "";
          const estimate = result.classifier.estimate != null ? Math.round(result.classifier.estimate * 100) : null;
          const signalSummary =
            result.warning_evidence.length > 0
              ? result.warning_evidence.map((signal) => EVIDENCE_LABELS[signal] ?? signal).join(" · ")
              : "No signal triggered";

          return (
            <li key={result.item_id} className="result-card">
              <div className="result-top">
                <span className={`badge ${result.overall_state}`}>{STATE_LABELS[result.overall_state]}</span>
                {estimate != null && <span className="confidence">Model estimate: {estimate}%</span>}
              </div>
              {preview && <p className="snippet">“{preview.slice(0, 120)}”</p>}
              {estimate != null && (
                <div className={`meter ${result.overall_state === "warning" ? "warning" : ""}`}>
                  <span style={{ width: `${Math.min(100, Math.max(8, estimate))}%` }} />
                </div>
              )}
              <div className="meta">
                <span className={`tag ${result.overall_state === "warning" ? "warning" : "neutral"}`}>
                  {signalSummary}
                </span>
              </div>
              {result.overall_state !== "unable_to_analyze" && (
                <p className="caveat">Estimate only. May be inaccurate.</p>
              )}
            </li>
          );
        })}
      </ul>

      {orderedResults.length > 15 && (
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
            Showing {paginatedResults.start + 1}–{paginatedResults.end} of {orderedResults.length}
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
