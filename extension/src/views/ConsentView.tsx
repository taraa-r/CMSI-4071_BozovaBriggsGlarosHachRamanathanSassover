// The consent screen shown before a scan that needs the user's OK: the first scan, and every
// scan that includes images.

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

/**
 * Render the consent screen: what RealEye will send to its server, with Continue and Cancel.
 *
 * @param props.pendingScanMode The mode of the scan waiting for consent.
 * @param props.includeImages Whether that scan includes images.
 * @param props.firstScan Whether it is the user's first scan (a fuller notice is shown).
 * @param props.headingRef Gets the heading, which Popup focuses.
 * @param props.onContinue Called when the user agrees.
 * @param props.onCancel Called when the user cancels.
 * @returns The consent screen.
 */
export default function ConsentView({
  pendingScanMode,
  includeImages,
  firstScan,
  headingRef,
  onContinue,
  onCancel,
}: Props) {
  const scope = pendingScanMode === "screen" ? "visible" : "selected";
  return (
    <section className="consent-card" role="dialog" aria-modal="true" aria-labelledby="realeye-consent-title">
      <h2 id="realeye-consent-title" ref={headingRef} tabIndex={-1}>
        {firstScan ? "Before the first scan" : "Allow image analysis?"}
      </h2>
      {includeImages ? (
        <p>
          RealEye sends the page address, {scope} text and up to {MAX_IMAGES_PER_SCAN} {scope} images to its analysis
          service. Images are sent as the original files, including any embedded information. RealEye does not save any
          of it.
        </p>
      ) : (
        <p>RealEye sends the page address and {scope} text to its analysis service. It does not save any of it.</p>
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
