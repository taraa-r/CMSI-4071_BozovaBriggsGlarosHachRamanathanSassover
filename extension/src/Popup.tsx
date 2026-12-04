// The extension popup. It holds the popup's state and the scan logic, and shows one view at a time:
//   tutorial (first run) -> upload notice (before the first scan) -> help, or
//   scan mode picker, with the scanning / error / results cards under it.
// The views themselves are in src/views. The CSS is in popupStyles.ts.

import { useEffect, useMemo, useRef, useState } from "react";
import { analyze, friendlyApiError, type ItemResult } from "./api";
import {
  applyRealEyeHighlights,
  clearRealEyeHighlights,
  extractSelectedTextBlocks,
  extractVisibleTextBlocks,
  type ExtractedTextBlock,
} from "./extract";
import {
  readOnboardingSettings,
  setTutorialCompleted,
  setUploadNoticeAcknowledged,
  shouldShowTutorial,
  shouldShowUploadNotice,
  type OnboardingSettings,
} from "./onboarding";
import { popupStyles } from "./popupStyles";
import type { ScanMode, Status } from "./popupTypes";
import {
  getPageHighlightPayload,
  isActiveScanToken,
  paginateRealEyeItems,
  sortRealEyeItems,
  type SkippedDisplayItem,
} from "./resultList";
import ConsentView from "./views/ConsentView";
import HelpView from "./views/HelpView";
import ResultsView from "./views/ResultsView";
import ScanModePicker from "./views/ScanModePicker";
import TutorialView from "./views/TutorialView";

// The RealEye shield logo, used in the header and the error card.
const SHIELD_PATH =
  "M12 2.75C8.98 2.75 6.5 4.71 6.5 7.67V9.9c0 3.62 2.07 6.83 5.2 8.64a1.3 1.3 0 0 0 1.2 0c3.13-1.81 5.2-5.02 5.2-8.64V7.67c0-2.96-2.48-4.92-5.5-4.92Zm-1.1 8.2 1.41 1.41 3.09-3.1 1.1 1.1-4.2 4.2-2.5-2.5 1.1-1.1Z";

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

  // Move keyboard focus to the new view's heading, so screen readers announce it.
  useEffect(() => {
    const frame = window.requestAnimationFrame?.(() => viewHeadingRef.current?.focus()) ?? null;
    return () => {
      if (frame != null) window.cancelAnimationFrame?.(frame);
    };
  }, [status.kind, helpOpen, tutorialOpen, tutorialStep, consentOpen]);

  // Outline the warnings on the current results page in the webpage itself.
  useEffect(() => {
    if (status.kind !== "done") return;

    const payload = getPageHighlightPayload(orderedResults, status.domMarkers, resultPage);

    void chrome.tabs
      .query({ active: true, currentWindow: true })
      .then(([tab]) => {
        if (!tab?.id) return;
        return chrome.scripting.executeScript({
          target: { tabId: tab.id },
          func: applyRealEyeHighlights,
          args: [payload],
        });
      })
      .catch(() => {
        // The page may no longer be available; popup results remain usable.
      });
  }, [resultPage, status, orderedResults]);

  // When the popup opens, load the saved settings and show the tutorial on first use.
  useEffect(() => {
    let cancelled = false;
    void readOnboardingSettings().then((settings) => {
      if (cancelled) return;
      setOnboarding(settings);
      if (shouldShowTutorial(settings)) {
        setTutorialStep(0);
        setTutorialOpen(true);
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  function openHelp() {
    helpOriginRef.current = status;
    setHelpOpen(true);
  }

  function closeHelp() {
    setHelpOpen(false);
    setStatus(helpOriginRef.current);
  }

  async function clearPageHighlights() {
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) return;
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: clearRealEyeHighlights,
      });
    } catch {
      // Ignore page highlight cleanup when the page context is unavailable.
    }
  }

  function cancelScan() {
    activeScanRef.current += 1;
    setResultPage(0);
    void clearPageHighlights();
    setStatus({ kind: "idle" });
  }

  function closeResults() {
    activeScanRef.current += 1;
    setResultPage(0);
    void clearPageHighlights();
    setStatus({ kind: "idle" });
  }

  /**
   * Scan the active tab:
   *   1. Run the extractor for the mode inside the page to collect text blocks.
   *   2. Keep blocks that are too short or too long out of the request; they are listed as skipped.
   *   3. Send the rest to the server in batches of 10 (the API's per-request limit).
   *   4. Show the results.
   * If another scan starts or this one is cancelled meanwhile, its results are dropped (scan token).
   */
  async function startScan(requestedMode: ScanMode = scanMode) {
    const scanToken = ++activeScanRef.current;
    setResultPage(0);
    setStatus({ kind: "scanning" });
    await clearPageHighlights();
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id || !tab.url) throw new Error("No active tab found.");

      const extractionFunction = (
        requestedMode === "screen" ? extractVisibleTextBlocks : extractSelectedTextBlocks
      ) as (...args: unknown[]) => unknown;
      let extractedBlocks: Array<ExtractedTextBlock | string> = [];
      try {
        const [injection] = await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          func: extractionFunction,
        });
        extractedBlocks = (injection.result ?? []) as Array<ExtractedTextBlock | string>;
      } catch {
        throw new Error("Chrome does not allow RealEye to scan this page.");
      }

      if (!isActiveScanToken(activeScanRef.current, scanToken)) return;

      const blocks = extractedBlocks.map((block) =>
        typeof block === "string"
          ? { id: crypto.randomUUID(), text: block, selector: "" }
          : {
              id: block.id ?? crypto.randomUUID(),
              text: block.text ?? "",
              selector: block.selector ?? "",
              skipped: block.skipped === true,
              skipExplanation: block.skipExplanation,
            },
      );

      if (blocks.length === 0) {
        const noVisibleTextMessage =
          requestedMode === "screen"
            ? "No eligible visible text was found in the current viewport. Scroll to the article content and try again."
            : "No text was selected on this page. Select webpage text and try again.";
        throw new Error(noVisibleTextMessage);
      }

      const scanId = crypto.randomUUID();
      const textMap = new Map<string, string>();
      const markerMap = new Map<string, string>();
      const allResults: ItemResult[] = [];
      const skipped: SkippedDisplayItem[] = [];
      const validBlocks = blocks.filter((block) => !block.skipped);

      for (const block of blocks) {
        if (!block.skipped) continue;
        const itemId = crypto.randomUUID();
        textMap.set(itemId, block.text);
        skipped.push({
          item_id: itemId,
          domMarkerId: block.id,
          text: block.text,
          explanation: block.skipExplanation ?? "Unable to analyze",
        });
      }

      for (let index = 0; index < validBlocks.length; index += 10) {
        const batch = validBlocks.slice(index, index + 10);
        const items = batch.map((block) => {
          const itemId = crypto.randomUUID();
          textMap.set(itemId, block.text);
          markerMap.set(itemId, block.id);
          return { item_id: itemId, type: "text" as const, text: block.text };
        });

        const response = await analyze({
          scan_id: scanId,
          page_url: tab.url,
          scan_time: new Date().toISOString(),
          items,
        });

        allResults.push(...response.results);
        if (!isActiveScanToken(activeScanRef.current, scanToken)) return;
      }

      if (!isActiveScanToken(activeScanRef.current, scanToken)) return;

      setStatus({ kind: "done", results: allResults, skipped, texts: textMap, domMarkers: markerMap });
    } catch (err) {
      if (!isActiveScanToken(activeScanRef.current, scanToken)) return;
      const message = friendlyApiError(err);
      setStatus({ kind: "error", message });
    }
  }

  async function completeTutorial() {
    await setTutorialCompleted();
    setOnboarding((current) => ({ ...current, onboardingCompleted: true }));
    setTutorialOpen(false);
    setTutorialStep(0);
  }

  function skipTutorial() {
    void completeTutorial();
  }

  function replayTutorial() {
    setHelpOpen(false);
    setTutorialStep(0);
    setTutorialOpen(true);
  }

  function cancelUploadConsent() {
    setConsentOpen(false);
    setStatus({ kind: "idle" });
  }

  async function continueUploadConsent() {
    await setUploadNoticeAcknowledged();
    setOnboarding((current) => ({ ...current, uploadNoticeAcknowledged: true }));
    const mode = pendingScanMode;
    setConsentOpen(false);
    await startScan(mode);
  }

  // Start a scan, or show the upload notice first if the user hasn't seen it yet.
  function requestScan(mode: ScanMode) {
    setScanMode(mode);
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
          {!helpOpen && !tutorialOpen && !consentOpen && (
            <button type="button" className="help-button" onClick={openHelp} aria-label="Open RealEye help">
              Help
            </button>
          )}
        </header>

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

            {status.kind === "scanning" && (
              <div className="scanning-card">
                <div className="status-row">
                  <div className="spinner" aria-hidden="true" />
                  <p className="status-copy">Scanning in progress...</p>
                </div>
                <p className="microcopy">This may take a few moments. Please don't close the popup or navigate away.</p>
              </div>
            )}

            {status.kind === "error" && (
              <div className="error-card">
                <div className="error-title">
                  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path d={SHIELD_PATH} fill="currentColor" />
                  </svg>
                  <span>Scan error</span>
                </div>
                <p className="microcopy">{status.message}</p>
                <button type="button" className="action-button" onClick={cancelScan}>
                  Try again
                </button>
              </div>
            )}

            {status.kind === "done" && (
              <ResultsView
                status={status}
                orderedResults={orderedResults}
                paginatedResults={paginatedResults}
                resultPage={resultPage}
                setResultPage={setResultPage}
                headingRef={viewHeadingRef}
                onClose={closeResults}
              />
            )}
          </>
        )}
      </main>
    </>
  );
}
