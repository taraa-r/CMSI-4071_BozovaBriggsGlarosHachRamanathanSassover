// The popup's top bar: the RealEye logo and name, and the Help button (Back while Help is open).

import RealEyeMark from "./RealEyeMark";

interface Props {
  // The Help button is hidden while the tutorial, upload notice or Help view is open.
  showHelpButton: boolean;
  // While the Help view is open, the same spot shows Back instead.
  helpOpen: boolean;
  onOpenHelp: () => void;
  onCloseHelp: () => void;
}

/**
 * Render the top bar.
 *
 * @param props.showHelpButton Whether to show the Help button.
 * @param props.helpOpen Whether the Help view is open, so Back is shown in the Help button's place.
 * @param props.onOpenHelp Called when the Help button is clicked.
 * @param props.onCloseHelp Called when Back is clicked.
 * @returns The header element.
 */
export default function PopupHeader({ showHelpButton, helpOpen, onOpenHelp, onCloseHelp }: Props) {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          <RealEyeMark />
        </div>
        <div className="brand-copy">
          <span className="eyebrow">AI content scan</span>
          <h1>RealEye</h1>
        </div>
      </div>
      {helpOpen ? (
        <button type="button" className="help-button" onClick={onCloseHelp} aria-label="Close help and go back">
          Back
        </button>
      ) : (
        showHelpButton && (
          <button type="button" className="help-button" onClick={onOpenHelp} aria-label="Open RealEye help">
            Help
          </button>
        )
      )}
    </header>
  );
}
