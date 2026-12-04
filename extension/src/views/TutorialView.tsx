// The first-run tutorial: one page per entry in TUTORIAL_STEPS (onboarding.ts).

import type { Dispatch, RefObject, SetStateAction } from "react";
import { TUTORIAL_STEPS } from "../onboarding";

interface Props {
  step: number;
  setStep: Dispatch<SetStateAction<number>>;
  // Popup moves keyboard focus to this view's heading when it opens.
  headingRef: RefObject<HTMLHeadingElement>;
  onFinish: () => void;
  onSkip: () => void;
}

/**
 * Render one tutorial page with Back, Next/Finish and Skip buttons.
 *
 * @param props.step The page shown (from 0).
 * @param props.setStep Changes the page.
 * @param props.headingRef Gets the page title, which Popup focuses.
 * @param props.onFinish Called by "Finish" on the last page.
 * @param props.onSkip Called by "Skip Tutorial".
 * @returns The tutorial card.
 */
export default function TutorialView({ step, setStep, headingRef, onFinish, onSkip }: Props) {
  return (
    <section className="tutorial-card" aria-labelledby="realeye-tutorial-title">
      <p className="tutorial-progress" aria-live="polite">
        Step {step + 1} of {TUTORIAL_STEPS.length}
      </p>
      <h2 id="realeye-tutorial-title" ref={headingRef} tabIndex={-1}>
        {TUTORIAL_STEPS[step].title}
      </h2>
      <p className="tutorial-copy">{TUTORIAL_STEPS[step].body}</p>
      <div className="tutorial-progress-dots" aria-hidden="true">
        {TUTORIAL_STEPS.map((tutorialStep, index) => (
          <span key={tutorialStep.title} className={index === step ? "active" : ""} />
        ))}
      </div>
      <div className="tutorial-actions">
        <button
          type="button"
          className="secondary-button"
          disabled={step === 0}
          onClick={() => setStep((current) => Math.max(0, current - 1))}
        >
          Back
        </button>
        {step < TUTORIAL_STEPS.length - 1 ? (
          <button
            type="button"
            className="action-button"
            onClick={() => setStep((current) => Math.min(TUTORIAL_STEPS.length - 1, current + 1))}
          >
            Next
          </button>
        ) : (
          <button type="button" className="action-button" onClick={onFinish}>
            Finish
          </button>
        )}
      </div>
      <button type="button" className="text-button" onClick={onSkip}>
        Skip Tutorial
      </button>
    </section>
  );
}
