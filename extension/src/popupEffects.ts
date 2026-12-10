// React effects used by Popup.tsx: focus handling, page highlights, and loading saved settings.

import { useEffect, type DependencyList, type RefObject } from "react";
import { applyRealEyeHighlights } from "./extract";
import { readOnboardingSettings, type OnboardingSettings } from "./onboarding";
import type { Status } from "./popupTypes";
import { getPageHighlightPayload, type sortRealEyeItems } from "./resultList";
import type { ItemResult } from "./api";

type OrderedEntry = ReturnType<typeof sortRealEyeItems<ItemResult>>[number];

/**
 * Move keyboard focus to the current view's heading whenever the view changes, so screen readers
 * announce the new view. The focus happens on the next animation frame, after the view renders.
 *
 * @param headingRef The heading of the view on screen.
 * @param viewDependencies Values that change when the view changes.
 */
export function useFocusOnViewChange(headingRef: RefObject<HTMLHeadingElement>, viewDependencies: DependencyList) {
  useEffect(() => {
    const frame = window.requestAnimationFrame?.(() => headingRef.current?.focus()) ?? null;
    return () => {
      // The view changed again before the frame ran: don't focus the old heading.
      if (frame != null) window.cancelAnimationFrame?.(frame);
    };
  }, viewDependencies);
}

/**
 * Outline the warnings on the current results page in the webpage itself.
 *
 * Side effect: runs applyRealEyeHighlights in the active tab, which replaces any earlier
 * RealEye outlines. Failures (for example a closed tab) are ignored.
 *
 * @param status The popup's status. Nothing happens unless it is "done".
 * @param orderedResults All results in display order.
 * @param resultPage The results page on screen.
 */
export function usePageHighlights(status: Status, orderedResults: OrderedEntry[], resultPage: number) {
  useEffect(() => {
    if (status.kind !== "done") return;

    const payload = getPageHighlightPayload(orderedResults, status.domMarkers, resultPage);

    void chrome.scripting
      .executeScript({
        target: { tabId: status.tabId },
        func: applyRealEyeHighlights,
        args: [payload],
      })
      .catch(() => {
        // The page may no longer be available; popup results remain usable.
      });
  }, [resultPage, status, orderedResults]);
}

/**
 * Read the saved onboarding settings once, when the popup opens.
 *
 * @param onLoaded Called with the settings, unless the popup closed first.
 */
export function useOnboardingSettings(onLoaded: (settings: OnboardingSettings) => void) {
  useEffect(() => {
    // Set when the popup unmounts, so a late answer is ignored.
    let cancelled = false;
    void readOnboardingSettings()
      .then((settings) => {
        if (cancelled) return;
        onLoaded(settings);
      })
      .catch(() => {
        if (!cancelled) onLoaded({ onboardingCompleted: false, uploadNoticeAcknowledged: false });
      });
    return () => {
      cancelled = true;
    };
  }, []);
}
