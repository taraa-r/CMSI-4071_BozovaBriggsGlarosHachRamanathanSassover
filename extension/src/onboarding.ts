// First-run tutorial and the one-time upload notice ("Before the first scan").
// Whether the user has finished each is saved in Chrome sync storage.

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
    body: "RealEye helps identify text that may be AI-generated. Results are estimates, not definitive proof.",
  },
  {
    title: "Screen Scan",
    body: "Screen Scan analyzes eligible text currently visible in your browser viewport. Scroll to another part of the page and scan again to check more content.",
  },
  {
    title: "Selected Content",
    body: "Before opening RealEye, select or highlight specific text on the webpage. Selected Content analyzes only that selected text, not the rest of the page.",
  },
  {
    title: "Understanding Results",
    body: "Possible AI shows a warning result. No AI signs found means no configured warning triggered. Inconclusive means checks did not produce a strong result. Skipped text was outside the 200–5000 character range. Use Open Explanation for details and Dismiss to remove one warning.",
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
