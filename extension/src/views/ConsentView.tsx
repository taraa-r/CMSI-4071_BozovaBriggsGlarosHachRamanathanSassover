// The one-time notice shown before the first scan, saying what text will be sent to the server.

import type { RefObject } from "react";
import type { ScanMode } from "../popupTypes";

interface Props {
  // The scan the user asked for; it starts only if they continue.
  pendingScanMode: ScanMode;
  headingRef: RefObject<HTMLHeadingElement>;
  onContinue: () => void;
  onCancel: () => void;
}

/**
 * Render the upload notice, worded for the scan mode the user chose.
 *
 * @param props.pendingScanMode The mode of the scan waiting to start.
 * @param props.headingRef Gets the notice's title, which Popup focuses.
 * @param props.onContinue Called by "Continue with Scan".
 * @param props.onCancel Called by "Cancel".
 * @returns The notice dialog.
 */
export default function ConsentView({ pendingScanMode, headingRef, onContinue, onCancel }: Props) {
  return (
    <section className="consent-card" role="dialog" aria-modal="true" aria-labelledby="realeye-consent-title">
      <h2 id="realeye-consent-title" ref={headingRef} tabIndex={-1}>
        Before the first scan
      </h2>
      <p>
        RealEye extracts eligible text from the{" "}
        {pendingScanMode === "screen" ? "currently visible webpage viewport" : "text you selected on the webpage"}.
      </p>
      <p>
        {pendingScanMode === "screen"
          ? "Screen Scan does not collect images. Eligible text is sent to the RealEye backend for analysis."
          : "Selected Content analyzes only the text you selected. That selected text is sent to the RealEye backend for analysis."}
      </p>
      <p>The scan has not started yet.</p>
      <div className="consent-actions">
        <button type="button" className="action-button" onClick={onContinue}>
          Continue with Scan
        </button>
        <button type="button" className="secondary-button" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </section>
  );
}
