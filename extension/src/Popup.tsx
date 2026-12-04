// The extension popup. It holds the popup's state and the scan logic, and shows one view at a time:
//   tutorial (first run) -> upload notice (before the first scan) -> help, or
//   scan mode picker, with the scanning / error / results cards under it.
// The views are in src/views, the scan steps in scan.ts, the effects in popupEffects.ts, and the
// CSS in popupStyles.ts.
//
// Popup is a React component: like a class, it groups state with the handlers that change it,
// so it is longer than one function. Each handler inside it is short.

import { useMemo, useRef, useState } from "react";
import { friendlyApiError } from "./api";
import { clearRealEyeHighlights } from "./extract";
import {
  setTutorialCompleted,
  setUploadNoticeAcknowledged,
  shouldShowTutorial,
  shouldShowUploadNotice,
  type OnboardingSettings,
} from "./onboarding";
import { useFocusOnViewChange, useOnboardingSettings, usePageHighlights } from "./popupEffects";
import { popupStyles } from "./popupStyles";
import type { ScanMode, Status } from "./popupTypes";
import { isActiveScanToken, paginateRealEyeItems, sortRealEyeItems } from "./resultList";
import { analyzeBlocks, extractBlocks, getActiveTab, noTextMessage, normalizeBlocks } from "./scan";
import ConsentView from "./views/ConsentView";
import HelpView from "./views/HelpView";
import PopupHeader from "./views/PopupHeader";
import ResultsView from "./views/ResultsView";
import ScanModePicker from "./views/ScanModePicker";
import { ErrorCard, ScanningCard } from "./views/ScanStatusCards";
import TutorialView from "./views/TutorialView";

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
  const [consentOpen, setConsentOpen] = useState(false);
  const [pendingScanMode, setPendingScanMode] = useState<ScanMode>("screen");
  // Assume both are done until Chrome storage is read, so nothing flashes on screen.
  const [onboarding, setOnboarding] = useState<OnboardingSettings>({
    onboardingCompleted: true,
    uploadNoticeAcknowledged: true,
  });
  // Goes up by one for every new or cancelled scan, so a scan still running can tell it is out of date.
  const activeScanRef = useRef(0);
  // What to show again when Help is closed.
  const helpOriginRef = useRef<Status>(status);
  // The heading of the view on screen. It gets keyboard focus whenever the view changes.
  const viewHeadingRef = useRef<HTMLHeadingElement>(null);

  const orderedResults = useMemo(() => {
    if (status.kind !== "done") return [];
    return sortRealEyeItems(status.results, status.skipped);
  }, [status]);

  const paginatedResults = useMemo(
    () => paginateRealEyeItems(orderedResults, resultPage),
    [orderedResults, resultPage],
  );

  useFocusOnViewChange(viewHeadingRef, [status.kind, helpOpen, tutorialOpen, tutorialStep, consentOpen]);
  usePageHighlights(status, orderedResults, resultPage);
  useOnboardingSettings((settings) => {
    setOnboarding(settings);
    // First use: open the tutorial.
    if (shouldShowTutorial(settings)) {
      setTutorialStep(0);
      setTutorialOpen(true);
    }
  });

  /** Open Help, remembering what was on screen so closeHelp can bring it back. */
  function openHelp() {
    helpOriginRef.current = status;
    setHelpOpen(true);
  }

  /** Close Help and show what was on screen before it. */
  function closeHelp() {
    setHelpOpen(false);
    setStatus(helpOriginRef.current);
  }

  /**
   * Remove RealEye's outlines from the active tab.
   * Errors are ignored: the tab may be closed or not scriptable.
   */
  async function clearPageHighlights() {
    try {
      const tab = await getActiveTab();
      if (!tab?.id) return;
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: clearRealEyeHighlights,
      });
    } catch {
      // Ignore page highlight cleanup when the page context is unavailable.
    }
  }

  /**
   * Go back to the home view: drop any running scan (its results will be ignored), go back to
   * the first results page, and clear the page outlines. Used by "Try again" and "Close".
   */
  function returnHome() {
    activeScanRef.current += 1;
    setResultPage(0);
    void clearPageHighlights();
    setStatus({ kind: "idle" });
  }

  /**
   * Scan the active tab:
   *   1. Run the extractor for the mode inside the page to collect text blocks.
   *   2. Send the blocks to the server (scan.ts), leaving out skipped ones.
   *   3. Show the results, or an error message.
   * If another scan starts or this one is cancelled meanwhile, its results are dropped (scan token).
   *
   * @param requestedMode The scan mode; defaults to the selected one.
   */
  async function startScan(requestedMode: ScanMode = scanMode) {
    const scanToken = ++activeScanRef.current;
    const isCurrentScan = () => isActiveScanToken(activeScanRef.current, scanToken);
    setResultPage(0);
    setStatus({ kind: "scanning" });
    await clearPageHighlights();
    try {
      const tab = await getActiveTab();
      if (!tab?.id || !tab.url) throw new Error("No active tab found.");

      const extractedBlocks = await extractBlocks(tab.id, requestedMode);
      if (!isCurrentScan()) return;

      const blocks = normalizeBlocks(extractedBlocks);
      if (blocks.length === 0) throw new Error(noTextMessage(requestedMode));

      const outcome = await analyzeBlocks(blocks, tab.url, isCurrentScan);
      if (!isCurrentScan()) return;

      setStatus({ kind: "done", ...outcome });
    } catch (err) {
      // Errors from a scan that was cancelled or replaced are not shown.
      if (!isCurrentScan()) return;
      setStatus({ kind: "error", message: friendlyApiError(err) });
    }
  }

  /** Finish the tutorial: save that it was completed and close it. */
  async function completeTutorial() {
    await setTutorialCompleted();
    setOnboarding((current) => ({ ...current, onboardingCompleted: true }));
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

  /** Close the upload notice without scanning. */
  function cancelUploadConsent() {
    setConsentOpen(false);
    setStatus({ kind: "idle" });
  }

  /** Save that the upload notice was accepted, close it, and start the scan the user asked for. */
  async function continueUploadConsent() {
    await setUploadNoticeAcknowledged();
    setOnboarding((current) => ({ ...current, uploadNoticeAcknowledged: true }));
    const mode = pendingScanMode;
    setConsentOpen(false);
    await startScan(mode);
  }

  /**
   * Start a scan, or show the upload notice first if the user hasn't accepted it yet.
   *
   * @param mode The scan mode.
   */
  function requestScan(mode: ScanMode) {
    setScanMode(mode);
    // First scan: ask first and remember the mode for continueUploadConsent.
    if (shouldShowUploadNotice(onboarding)) {
      setPendingScanMode(mode);
      setConsentOpen(true);
      return;
    }
    void startScan(mode);
  }

  return (
    <>
      <style>{popupStyles}</style>
      <main className="popup-shell">
        <PopupHeader showHelpButton={!helpOpen && !tutorialOpen && !consentOpen} onOpenHelp={openHelp} />

        {tutorialOpen && (
          <TutorialView
            step={tutorialStep}
            setStep={setTutorialStep}
            headingRef={viewHeadingRef}
            onFinish={() => void completeTutorial()}
            onSkip={skipTutorial}
          />
        )}

        {consentOpen && (
          <ConsentView
            pendingScanMode={pendingScanMode}
            headingRef={viewHeadingRef}
            onContinue={() => void continueUploadConsent()}
            onCancel={cancelUploadConsent}
          />
        )}

        {!tutorialOpen && !consentOpen && helpOpen && (
          <HelpView headingRef={viewHeadingRef} onReplayTutorial={replayTutorial} onBack={closeHelp} />
        )}

        {!tutorialOpen && !consentOpen && !helpOpen && (
          <>
            <ScanModePicker
              scanMode={scanMode}
              onSelectMode={setScanMode}
              onStartScan={() => requestScan(scanMode)}
              headingRef={viewHeadingRef}
            />

            {status.kind === "scanning" && <ScanningCard />}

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
