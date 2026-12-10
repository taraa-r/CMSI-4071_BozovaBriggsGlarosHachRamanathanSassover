// The extension popup. It holds the popup's state and the scan logic, and shows one view at a time:
//   tutorial (first run) -> upload notice (before the first scan) -> help, or
//   scan mode picker, with the scanning / error / results cards under it.
// The views are in src/views, the scan steps in scan.ts, the effects in popupEffects.ts, and the
// CSS in popupStyles.ts.
//
// Popup is a React component: like a class, it groups state with the handlers that change it,
// so it is longer than one function. Each handler inside it is short.

import { useEffect, useMemo, useRef, useState } from "react";
import { friendlyApiError } from "./api";
import { applyRealEyeHighlights } from "./extract";
import {
  requiresScanConsent,
  setTutorialCompleted,
  setUploadNoticeAcknowledged,
  shouldShowTutorial,
  shouldShowUploadNotice,
  type OnboardingSettings,
} from "./onboarding";
import { useFocusOnViewChange, useOnboardingSettings, usePageHighlights } from "./popupEffects";
import { popupStyles } from "./popupStyles";
import type { ScanMode, Status } from "./popupTypes";
import { getPagePositions, paginateRealEyeItems, sortRealEyeItems } from "./resultList";
import { getActiveTab, scanPage, ScanPageError, type ScanChoice } from "./scan";
import ConsentView from "./views/ConsentView";
import HelpView from "./views/HelpView";
import PopupHeader from "./views/PopupHeader";
import ResultsView from "./views/ResultsView";
import ScanModePicker from "./views/ScanModePicker";
import { ErrorCard, ScanningCard } from "./views/ScanStatusCards";
import TutorialView from "./views/TutorialView";

/**
 * Remove RealEye's outlines and labels from a tab, if it can still be reached.
 *
 * Side effect: changes the page in the tab. Errors (the tab closed or navigated) are ignored.
 *
 * @param tabId The tab to clear, or null for none.
 */
async function clearPageHighlights(tabId: number | null) {
  if (tabId == null) return;
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      func: applyRealEyeHighlights,
      args: [[]],
    });
  } catch {
    // The tab may have closed or navigated.
  }
}

/**
 * The popup's root component.
 *
 * @returns The whole popup.
 */
export default function Popup() {
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [scanMode, setScanMode] = useState<ScanMode>("screen");
  const [resultPage, setResultPage] = useState(0);
  const [helpOpen, setHelpOpen] = useState(false);
  const [tutorialOpen, setTutorialOpen] = useState(false);
  const [tutorialStep, setTutorialStep] = useState(0);
  const [pendingChoice, setPendingChoice] = useState<ScanChoice | null>(null);
  const [onboarding, setOnboarding] = useState<OnboardingSettings | null>(null);
  const activeScanRef = useRef<AbortController | null>(null);
  const highlightTabRef = useRef<number | null>(null);
  // The heading of the view on screen. It gets keyboard focus whenever the view changes.
  const viewHeadingRef = useRef<HTMLHeadingElement>(null);

  // Closing the popup cancels a running scan.
  useEffect(() => {
    const cancelScan = () => activeScanRef.current?.abort();
    window.addEventListener("pagehide", cancelScan);
    return () => window.removeEventListener("pagehide", cancelScan);
  }, []);

  const orderedResults = useMemo(() => {
    if (status.kind !== "done") return [];
    const positions = getPagePositions(status.pageOrder, status.domMarkers, status.skipped);
    return sortRealEyeItems(status.results, status.skipped, positions);
  }, [status]);

  const paginatedResults = useMemo(
    () => paginateRealEyeItems(orderedResults, resultPage),
    [orderedResults, resultPage],
  );

  useFocusOnViewChange(viewHeadingRef, [status.kind, helpOpen, tutorialOpen, tutorialStep, pendingChoice]);
  usePageHighlights(status, orderedResults, resultPage);
  useOnboardingSettings((settings) => {
    setOnboarding(settings);
    // First use: open the tutorial.
    if (shouldShowTutorial(settings)) {
      setTutorialStep(0);
      setTutorialOpen(true);
    }
  });

  /** Cancel any scan, clear the page's highlights and go back to the scan mode picker. */
  function returnHome() {
    activeScanRef.current?.abort();
    setResultPage(0);
    void clearPageHighlights(highlightTabRef.current);
    setStatus({ kind: "idle" });
  }

  /**
   * Scan the active tab and show the results, or an error card if the scan fails. A new scan
   * cancels the one before it.
   *
   * Side effects: clears highlights from the last scanned tab and remembers this one.
   *
   * @param choice Whether to check text only, or text and images.
   */
  async function startScan(choice: ScanChoice) {
    activeScanRef.current?.abort();
    const controller = new AbortController();
    activeScanRef.current = controller;
    const { signal } = controller;
    setResultPage(0);
    setStatus({ kind: "scanning" });

    try {
      await clearPageHighlights(highlightTabRef.current);
      signal.throwIfAborted();
      const tab = await getActiveTab();
      if (!tab?.id || !tab.url) throw new ScanPageError("No active tab found.");

      // Clear outlines from a previous popup session on the current tab.
      if (highlightTabRef.current !== tab.id) await clearPageHighlights(tab.id);
      signal.throwIfAborted();
      highlightTabRef.current = tab.id;

      const outcome = await scanPage({ id: tab.id, url: tab.url }, scanMode, choice, signal);
      signal.throwIfAborted();
      setStatus({ kind: "done", tabId: tab.id, ...outcome });
    } catch (error) {
      if (signal.aborted) return;
      setStatus({
        kind: "error",
        message: error instanceof ScanPageError ? error.message : friendlyApiError(error),
      });
    }
  }

  /** Finish the tutorial: save that it was completed and close it. */
  async function completeTutorial() {
    await setTutorialCompleted();
    setOnboarding((current) => current && { ...current, onboardingCompleted: true });
    setTutorialOpen(false);
    setTutorialStep(0);
  }

  /** Skip the tutorial; it counts as completed. */
  function skipTutorial() {
    void completeTutorial();
  }

  /** Close Help and show the tutorial from the first step. */
  function replayTutorial() {
    setHelpOpen(false);
    setTutorialStep(0);
    setTutorialOpen(true);
  }

  /**
   * The user agreed on the consent screen: save that the first-scan notice was seen (undone if
   * saving fails), then start the scan they chose.
   */
  function continueUploadConsent() {
    if (!pendingChoice || !onboarding) return;
    const choice = pendingChoice;
    setPendingChoice(null);
    if (shouldShowUploadNotice(onboarding)) {
      setOnboarding({ ...onboarding, uploadNoticeAcknowledged: true });
      void setUploadNoticeAcknowledged().catch(() => {
        setOnboarding((current) => current && { ...current, uploadNoticeAcknowledged: false });
      });
    }
    void startScan(choice);
  }

  /**
   * Start a scan, first showing the consent screen when this scan needs it (the first scan, or
   * any scan with images).
   *
   * @param choice Whether to check text only, or text and images.
   */
  function requestScan(choice: ScanChoice) {
    if (!onboarding) return;
    if (requiresScanConsent(onboarding, choice)) {
      setPendingChoice(choice);
      return;
    }
    void startScan(choice);
  }

  return (
    <>
      <style>{popupStyles}</style>
      <main className="popup-shell">
        <PopupHeader
          showHelpButton={!helpOpen && !tutorialOpen && !pendingChoice && status.kind !== "scanning"}
          helpOpen={!tutorialOpen && !pendingChoice && helpOpen}
          onOpenHelp={() => setHelpOpen(true)}
          onCloseHelp={() => setHelpOpen(false)}
        />

        {tutorialOpen && (
          <TutorialView
            step={tutorialStep}
            setStep={setTutorialStep}
            headingRef={viewHeadingRef}
            onFinish={() => void completeTutorial()}
            onSkip={skipTutorial}
          />
        )}

        {pendingChoice && onboarding && (
          <ConsentView
            pendingScanMode={scanMode}
            includeImages={pendingChoice === "text_and_images"}
            firstScan={shouldShowUploadNotice(onboarding)}
            headingRef={viewHeadingRef}
            onContinue={continueUploadConsent}
            onCancel={() => setPendingChoice(null)}
          />
        )}

        {!tutorialOpen && !pendingChoice && helpOpen && (
          <HelpView headingRef={viewHeadingRef} onReplayTutorial={replayTutorial} />
        )}

        {!tutorialOpen && !pendingChoice && !helpOpen && (
          <>
            <ScanModePicker
              scanMode={scanMode}
              onSelectMode={setScanMode}
              onStartScan={requestScan}
              disabled={!onboarding || status.kind === "scanning"}
              headingRef={status.kind === "done" ? undefined : viewHeadingRef}
            />

            {status.kind === "idle" && <p className="home-note">Results are estimates and can be wrong.</p>}

            {status.kind === "scanning" && <ScanningCard onCancel={returnHome} />}

            {status.kind === "error" && <ErrorCard message={status.message} onTryAgain={returnHome} />}

            {status.kind === "done" && (
              <ResultsView
                status={status}
                orderedResults={orderedResults}
                paginatedResults={paginatedResults}
                resultPage={resultPage}
                setResultPage={setResultPage}
                headingRef={viewHeadingRef}
                onClose={returnHome}
              />
            )}
          </>
        )}
      </main>
    </>
  );
}
