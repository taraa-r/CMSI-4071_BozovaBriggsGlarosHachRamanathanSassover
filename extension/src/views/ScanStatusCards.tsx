// The cards shown under the scan mode picker while a scan runs and when it fails.

import RealEyeMark from "./RealEyeMark";

// Size of the RealEye mark on the error card, in pixels.
const ERROR_ICON_SIZE = 24;

/**
 * Render the "Scanning in progress" card.
 *
 * @returns The card element.
 */
export function ScanningCard({ onCancel }: { onCancel: () => void }) {
  return (
    <div className="scanning-card">
      <div className="status-row" role="status">
        <div className="spinner" aria-hidden="true" />
        <p className="status-copy">Scanning in progress...</p>
      </div>
      <p className="microcopy">This may take a few moments. Please don't close the popup or navigate away.</p>
      <button type="button" className="secondary-button" onClick={onCancel}>
        Cancel scan
      </button>
    </div>
  );
}

interface ErrorCardProps {
  message: string;
  onTryAgain: () => void;
}

/**
 * Render the scan error card.
 *
 * @param props.message The error message to show.
 * @param props.onTryAgain Called when "Try again" is clicked.
 * @returns The card element.
 */
export function ErrorCard({ message, onTryAgain }: ErrorCardProps) {
  return (
    <div className="error-card">
      <div className="error-title">
        <RealEyeMark size={ERROR_ICON_SIZE} />
        <span>Scan error</span>
      </div>
      <p className="microcopy">{message}</p>
      <button type="button" className="secondary-button" onClick={onTryAgain}>
        Try again
      </button>
    </div>
  );
}
