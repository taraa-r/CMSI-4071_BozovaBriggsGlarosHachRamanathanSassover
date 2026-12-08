// First-run tutorial and the one-time upload notice ("Before the first scan").
// Whether the user has finished each is saved in Chrome sync storage.

import type { ScanChoice } from "./scan";

/** chrome.storage.sync keys. */
export const ONBOARDING_KEY = "realeye_tutorial_completed";
export const UPLOAD_NOTICE_KEY = "realeye_upload_notice_acknowledged";

export type OnboardingSettings = {
  onboardingCompleted: boolean;
  uploadNoticeAcknowledged: boolean;
};

/** The tutorial pages, in order. */
export const TUTORIAL_STEPS = [
  {
    title: "Welcome to RealEye",
    body: "RealEye checks text and images for signs of AI generation. Results can be wrong.",
  },
  {
    title: "Screen Scan",
    body: "Screen Scan checks content visible on the page. Choose Scan with images to allow RealEye to download and send eligible image files for analysis.",
  },
  {
    title: "Selected Content",
    body: "Select part of the webpage before opening RealEye. Selected Content checks only the text you selected and, if you allow images, images inside the selection.",
  },
  {
    title: "Understanding Results",
    body: "Yellow means possible AI signs. Red means stronger signs. Green means the checks found no warning signs. On the webpage, select Open Explanation on a highlighted area for more details, or Dismiss to remove it.",
  },
] as const;

/** @returns True if the tutorial should open (it hasn't been completed or skipped). */
export function shouldShowTutorial(settings: OnboardingSettings): boolean {
  return !settings.onboardingCompleted;
}

/** @returns True if the upload notice should be shown before the next scan. */
export function shouldShowUploadNotice(settings: OnboardingSettings): boolean {
  return !settings.uploadNoticeAcknowledged;
}

/** Acknowledging the first scan never grants permission for a later image scan. */
export function requiresScanConsent(settings: OnboardingSettings, choice: ScanChoice): boolean {
  return choice === "text_and_images" || shouldShowUploadNotice(settings);
}

/**
 * Read both settings from Chrome sync storage.
 *
 * @returns The settings. Outside Chrome (in tests) both are false.
 */
export async function readOnboardingSettings(): Promise<OnboardingSettings> {
  // No Chrome storage (e.g. in tests): treat both as not done.
  if (typeof chrome === "undefined" || !chrome.storage?.sync) {
    return { onboardingCompleted: false, uploadNoticeAcknowledged: false };
  }
  const values = await chrome.storage.sync.get([ONBOARDING_KEY, UPLOAD_NOTICE_KEY]);
  return {
    onboardingCompleted: values[ONBOARDING_KEY] === true,
    uploadNoticeAcknowledged: values[UPLOAD_NOTICE_KEY] === true,
  };
}

/** Save that the tutorial was completed or skipped. Does nothing outside Chrome. */
export async function setTutorialCompleted(): Promise<void> {
  // Only save when Chrome storage is available.
  if (typeof chrome !== "undefined" && chrome.storage?.sync) {
    await chrome.storage.sync.set({ [ONBOARDING_KEY]: true });
  }
}

/** Save that the upload notice was accepted. Does nothing outside Chrome. */
export async function setUploadNoticeAcknowledged(): Promise<void> {
  // Only save when Chrome storage is available.
  if (typeof chrome !== "undefined" && chrome.storage?.sync) {
    await chrome.storage.sync.set({ [UPLOAD_NOTICE_KEY]: true });
  }
}
