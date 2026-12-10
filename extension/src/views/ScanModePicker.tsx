// The home view: choose Screen Scan or Selected Content, then start the scan.

import type { ReactNode, RefObject } from "react";
import { POPUP_MODE_COPY } from "../accessibility";
import type { ScanMode } from "../popupTypes";
import type { ScanChoice } from "../scan";

interface Props {
  scanMode: ScanMode;
  onSelectMode: (mode: ScanMode) => void;
  onStartScan: (choice: ScanChoice) => void;
  disabled: boolean;
  headingRef?: RefObject<HTMLHeadingElement>;
}

/**
 * Render the scan mode choice and the Start scan button.
 *
 * @param props.scanMode The selected mode.
 * @param props.onSelectMode Called with the mode the user clicks.
 * @param props.onStartScan Called when "Start scan" is clicked.
 * @param props.headingRef Gets the view's heading, which Popup focuses.
 * @returns The home card.
 */
export default function ScanModePicker({ scanMode, onSelectMode, onStartScan, disabled, headingRef }: Props) {
  return (
    <div className="hero-card">
      <h2 ref={headingRef} tabIndex={-1}>
        What would you like to scan?
      </h2>

      <div className="mode-list" role="group" aria-label="Select scan mode">
        <ModeOption mode="screen" selectedMode={scanMode} onSelectMode={onSelectMode}>
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
            <rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" strokeWidth="2" />
            <path d="M8 9h8M8 13h5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </svg>
        </ModeOption>

        <ModeOption mode="selected" selectedMode={scanMode} onSelectMode={onSelectMode}>
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
            <path d="M5 5h14v14H5z" stroke="currentColor" strokeWidth="2" />
            <path d="M8 12h8M12 8v8" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
          </svg>
        </ModeOption>
      </div>

      <div className="scan-actions">
        <button type="button" className="action-button" disabled={disabled} onClick={() => onStartScan("text")}>
          Scan text
        </button>
        <button
          type="button"
          className="secondary-button"
          disabled={disabled}
          onClick={() => onStartScan("text_and_images")}
        >
          Scan with images
        </button>
      </div>
    </div>
  );
}

interface ModeOptionProps {
  mode: ScanMode;
  selectedMode: ScanMode;
  onSelectMode: (mode: ScanMode) => void;
  // The mode's icon.
  children: ReactNode;
}

/**
 * Render one scan mode button, with its icon, title and description.
 *
 * @param props.mode The mode this button selects.
 * @param props.selectedMode The mode currently selected.
 * @param props.onSelectMode Called with this button's mode when it is clicked.
 * @param props.children The icon.
 * @returns The button.
 */
function ModeOption({ mode, selectedMode, onSelectMode, children }: ModeOptionProps) {
  return (
    <button
      type="button"
      className={`mode-option ${selectedMode === mode ? "selected" : ""}`}
      onClick={() => onSelectMode(mode)}
      aria-pressed={selectedMode === mode}
    >
      <div className="mode-option-inner">
        <div className="mode-icon" aria-hidden="true">
          {children}
        </div>
        <div>
          <span className="mode-title">{POPUP_MODE_COPY[mode].title}</span>
          <span className="mode-description">{POPUP_MODE_COPY[mode].description}</span>
        </div>
      </div>
    </button>
  );
}
