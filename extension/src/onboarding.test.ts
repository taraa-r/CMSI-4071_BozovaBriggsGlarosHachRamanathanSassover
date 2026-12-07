/// <reference types="node" />
import assert from "node:assert/strict";
import test from "node:test";

import {
  ONBOARDING_KEY,
  UPLOAD_NOTICE_KEY,
  TUTORIAL_STEPS,
  shouldShowTutorial,
  requiresScanConsent,
  shouldShowUploadNotice,
  readOnboardingSettings,
  setTutorialCompleted,
  setUploadNoticeAcknowledged,
} from "./onboarding.ts";

test("first-time users see a four-step tutorial", () => {
  assert.equal(TUTORIAL_STEPS.length, 4);
  assert.equal(shouldShowTutorial({ onboardingCompleted: false, uploadNoticeAcknowledged: false }), true);
});

test("returning users do not see the tutorial again", () => {
  assert.equal(shouldShowTutorial({ onboardingCompleted: true, uploadNoticeAcknowledged: false }), false);
});

test("tutorial and upload acknowledgement are separate settings", () => {
  assert.equal(shouldShowUploadNotice({ onboardingCompleted: true, uploadNoticeAcknowledged: false }), true);
  assert.equal(shouldShowTutorial({ onboardingCompleted: true, uploadNoticeAcknowledged: false }), false);
  assert.equal(shouldShowUploadNotice({ onboardingCompleted: false, uploadNoticeAcknowledged: true }), false);
});

test("Chrome sync storage persists onboarding and upload settings", async () => {
  const values: Record<string, unknown> = {};
  Object.assign(globalThis, {
    chrome: {
      storage: {
        sync: {
          get: async (keys: string[]) => Object.fromEntries(keys.map((key) => [key, values[key]])),
          set: async (items: Record<string, unknown>) => Object.assign(values, items),
        },
      },
    },
  });

  await setTutorialCompleted();
  await setUploadNoticeAcknowledged();
  assert.equal(values[ONBOARDING_KEY], true);
  assert.equal(values[UPLOAD_NOTICE_KEY], true);

  const settings = await readOnboardingSettings();
  assert.deepEqual(settings, { onboardingCompleted: true, uploadNoticeAcknowledged: true });
});

test("first-scan acknowledgement never carries over to image scans", () => {
  const returning = { onboardingCompleted: true, uploadNoticeAcknowledged: true };
  assert.equal(requiresScanConsent(returning, "text"), false);
  assert.equal(requiresScanConsent(returning, "text_and_images"), true);
  assert.equal(requiresScanConsent({ ...returning, uploadNoticeAcknowledged: false }, "text"), true);
  assert.ok(TUTORIAL_STEPS[1].body.includes("Scan with images"));
  assert.match(TUTORIAL_STEPS[3].body, /Yellow.+Red.+Green/);
});
