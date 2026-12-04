// The Help view: how to use RealEye and what each result means.

import type { RefObject } from "react";
import { HELP_STEPS, RESULT_MEANINGS } from "../accessibility";

interface Props {
  headingRef: RefObject<HTMLHeadingElement>;
  onReplayTutorial: () => void;
  onBack: () => void;
}

/**
 * Render the Help view.
 *
 * @param props.headingRef Gets the view's title, which Popup focuses.
 * @param props.onReplayTutorial Called by "Replay Tutorial".
 * @param props.onBack Called by "Back".
 * @returns The help card.
 */
export default function HelpView({ headingRef, onReplayTutorial, onBack }: Props) {
  return (
    <section className="help-card" aria-labelledby="realeye-help-title">
      <h2 id="realeye-help-title" ref={headingRef} tabIndex={-1}>
        RealEye Help
      </h2>
      <ol className="help-list">
        {HELP_STEPS.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>

      <div className="help-terms" aria-label="Result meanings">
        <div className="help-term">
          <strong>Possible AI:</strong> {RESULT_MEANINGS.possibleAi}
        </div>
        <div className="help-term">
          <strong>No AI signs found:</strong> {RESULT_MEANINGS.noAi}
        </div>
        <div className="help-term">
          <strong>Inconclusive:</strong> {RESULT_MEANINGS.inconclusive}
        </div>
        <div className="help-term">
          <strong>Skipped:</strong> {RESULT_MEANINGS.skipped}
        </div>
      </div>

      <button type="button" className="action-button" onClick={onReplayTutorial}>
        Replay Tutorial
      </button>
      <button type="button" className="text-button" onClick={onBack}>
        Back
      </button>
    </section>
  );
}
