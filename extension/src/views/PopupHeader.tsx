// The popup's top bar: the RealEye logo and name, and the Help button.

import { SHIELD_PATH } from "./shieldPath";

interface Props {
  // The Help button is hidden while the tutorial, upload notice or Help view is open.
  showHelpButton: boolean;
  onOpenHelp: () => void;
}

/**
 * Render the top bar.
 *
 * @param props.showHelpButton Whether to show the Help button.
 * @param props.onOpenHelp Called when the Help button is clicked.
 * @returns The header element.
 */
export default function PopupHeader({ showHelpButton, onOpenHelp }: Props) {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d={SHIELD_PATH} fill="white" />
          </svg>
        </div>
        <div className="brand-copy">
          <span className="eyebrow">AI content scan</span>
          <h1>RealEye</h1>
        </div>
      </div>
      {showHelpButton && (
        <button type="button" className="help-button" onClick={onOpenHelp} aria-label="Open RealEye help">
          Help
        </button>
      )}
    </header>
  );
}
