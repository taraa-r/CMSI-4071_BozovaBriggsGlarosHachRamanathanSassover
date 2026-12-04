// The home view: choose Screen Scan or Selected Content, then start the scan.

import type { RefObject } from "react";
import { POPUP_MODE_COPY } from "../accessibility";
import type { ScanMode } from "../popupTypes";

interface Props {
  scanMode: ScanMode;
  onSelectMode: (mode: ScanMode) => void;
  onStartScan: () => void;
  headingRef: RefObject<HTMLHeadingElement>;
}

export default function ScanModePicker({ scanMode, onSelectMode, onStartScan, headingRef }: Props) {
  return (
    <div className="hero-card">
      <h2 ref={headingRef} tabIndex={-1}>
        What would you like to scan?
      </h2>

      <div className="mode-list" role="group" aria-label="Select scan mode">
        <button
          type="button"
          className={`mode-option ${scanMode === "screen" ? "selected" : ""}`}
          onClick={() => onSelectMode("screen")}
          aria-pressed={scanMode === "screen"}
        >
          <div className="mode-option-inner">
            <div className="mode-icon" aria-hidden="true">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" strokeWidth="2" />
                <path d="M8 9h8M8 13h5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </div>
            <div>
              <span className="mode-title">{POPUP_MODE_COPY.screen.title}</span>
              <span className="mode-description">{POPUP_MODE_COPY.screen.description}</span>
            </div>
          </div>
        </button>

        <button
          type="button"
          className={`mode-option ${scanMode === "selected" ? "selected" : ""}`}
          onClick={() => onSelectMode("selected")}
          aria-pressed={scanMode === "selected"}
        >
          <div className="mode-option-inner">
            <div className="mode-icon" aria-hidden="true">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <path d="M5 5h14v14H5z" stroke="currentColor" strokeWidth="2" />
                <path d="M8 12h8M12 8v8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
            </div>
            <div>
              <span className="mode-title">{POPUP_MODE_COPY.selected.title}</span>
              <span className="mode-description">{POPUP_MODE_COPY.selected.description}</span>
            </div>
          </div>
        </button>
      </div>

      <button type="button" className="action-button" onClick={onStartScan}>
        Start scan
      </button>
    </div>
  );
}
