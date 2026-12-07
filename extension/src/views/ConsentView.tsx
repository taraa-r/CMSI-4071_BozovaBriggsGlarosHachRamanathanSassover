import type { RefObject } from "react";
import type { ScanMode } from "../popupTypes";
import { MAX_IMAGES_PER_SCAN } from "../scan";

interface Props {
  pendingScanMode: ScanMode;
  includeImages: boolean;
  firstScan: boolean;
  headingRef: RefObject<HTMLHeadingElement>;
  onContinue: () => void;
  onCancel: () => void;
}

export default function ConsentView({ pendingScanMode, includeImages, firstScan, headingRef, onContinue, onCancel }: Props) {
  const scope = pendingScanMode === "screen" ? "visible on the page" : "in your webpage selection";
  return (
    <section className="consent-card" role="dialog" aria-modal="true" aria-labelledby="realeye-consent-title">
      <h2 id="realeye-consent-title" ref={headingRef} tabIndex={-1}>
        {firstScan ? "Before the first scan" : "Allow image analysis?"}
      </h2>
      <p>RealEye sends the page address and eligible text {scope} to the RealEye analysis service.</p>
      {includeImages && (
        <p>
          RealEye will download up to {MAX_IMAGES_PER_SCAN} eligible images {scope} and send the original
          files, including any embedded information, to check for signs of AI generation.
        </p>
      )}
      <div className="consent-actions">
        <button type="button" className="action-button" onClick={onContinue}>
          {includeImages ? "Allow and scan" : "Continue with Scan"}
        </button>
        <button type="button" className="secondary-button" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </section>
  );
}
