/// <reference types="node" />
import assert from "node:assert/strict";
import test from "node:test";

import { getPageHighlightPayload, getPagePositions, paginateRealEyeItems, sortRealEyeItems } from "./resultList.ts";
import { cardExplanation, getResultStatus, imageModelUnavailable, RESULT_STATUS, shorten } from "./resultStatus.ts";
import type { ItemResult } from "./api.ts";

test("sortRealEyeItems puts warnings first, human results next, and skipped items last", () => {
  const classified = [
    { item_id: "human", overall_state: "inconclusive" as const },
    { item_id: "warning", overall_state: "warning" as const },
  ];
  const skipped = [
    {
      item_id: "skipped",
      domMarkerId: "realeye-short",
      text: "Short",
      explanation: "Too short to analyze",
    },
  ];

  const ordered = sortRealEyeItems(classified, skipped);
  assert.deepEqual(
    ordered.map((entry) => (entry.kind === "skipped" ? entry.item.item_id : entry.result.item_id)),
    ["warning", "human", "skipped"],
  );
});

test("paginateRealEyeItems shows 15-result pages and preserves range metadata", () => {
  const items = Array.from({ length: 42 }, (_, index) => index);
  assert.equal(paginateRealEyeItems(items, 0).items.length, 15);
  assert.equal(paginateRealEyeItems(items, 0).start, 0);
  assert.equal(paginateRealEyeItems(items, 1).start, 15);
  assert.equal(paginateRealEyeItems(items, 2).end, 42);
  assert.equal(paginateRealEyeItems(items, 99).end, 42);
});

test("getPageHighlightPayload only includes warning results on the current page", () => {
  const ordered = [
    {
      kind: "classified" as const,
      result: { item_id: "w1", overall_state: "warning" as const, explanation: "Actual warning explanation" },
    },
    { kind: "classified" as const, result: { item_id: "h1", overall_state: "inconclusive" as const } },
    { kind: "skipped" as const, item: { item_id: "s1", domMarkerId: "m-s1", text: "Short", explanation: "Too short" } },
  ];
  const payload = getPageHighlightPayload(ordered, new Map([["w1", "m-w1"]]), 0);
  assert.deepEqual(payload, [
    {
      item_id: "w1",
      domMarkerId: "m-w1",
      appearance: RESULT_STATUS.possible,
      explanation: "Actual warning explanation",
    },
  ]);
});

function modelResult(
  type: ItemResult["type"],
  estimate: number,
  threshold: number,
  state?: ItemResult["overall_state"],
) {
  return {
    type,
    overall_state: state ?? (estimate >= threshold ? "warning" : "inconclusive"),
    classifier: { status: "completed", estimate, threshold, estimate_kind: "model_estimate" },
  } as const;
}

test("warning tiers preserve backend states and apply the 88% boundary only to text", () => {
  assert.equal(getResultStatus(modelResult("text", 0.81, 0.8118)), "inconclusive");
  assert.equal(getResultStatus(modelResult("text", 0.811799, 0.8118)), "inconclusive");
  assert.equal(getResultStatus(modelResult("text", 0.8118, 0.8118)), "possible");
  assert.equal(getResultStatus(modelResult("text", 0.87999, 0.8118)), "possible");
  assert.equal(getResultStatus(modelResult("text", 0.88, 0.8118)), "strong");
  assert.equal(getResultStatus(modelResult("text", 0.9, 0.95)), "inconclusive");
  assert.equal(getResultStatus(modelResult("image", 0.6205, 0.6205)), "possible");
  assert.equal(getResultStatus(modelResult("image", 0.94, 0.6205)), "possible");
  assert.equal(getResultStatus({ overall_state: "warning", type: "image" }), "possible");
  assert.equal(getResultStatus(modelResult("image", 0.99, 0.6205, "unable_to_analyze")), "unable_to_analyze");
});

test("mixed results prioritize red, then yellow, and derive matching page highlights", () => {
  const items = [
    { item_id: "yellow", ...modelResult("image", 0.74, 0.6205) },
    { item_id: "green", ...modelResult("image", 0.2, 0.6205) },
    { item_id: "red", ...modelResult("text", 0.88, 0.8118) },
    ...Array.from({ length: 15 }, (_, i) => ({
      item_id: `text-${i}`,
      ...modelResult("text", 0.84, 0.8118),
    })),
  ];
  const ordered = sortRealEyeItems(items, []);
  const markers = new Map(items.map(({ item_id }) => [item_id, `marker-${item_id}`]));
  const first = getPageHighlightPayload(ordered, markers, 0);
  assert.equal(first.length, 15);
  assert.equal(first[0].domMarkerId, "marker-red");
  assert.equal(first[0].appearance.label, RESULT_STATUS.strong.label);
  assert.equal(first[1].domMarkerId, "marker-yellow");
  assert.equal(first[1].appearance.label, RESULT_STATUS.possible.label);
  const next = getPageHighlightPayload(ordered, markers, 1);
  assert.deepEqual(
    next.map(({ item_id }) => item_id),
    ["text-13", "text-14"],
  );
});

test("cardExplanation drops the estimate sentence from image cards only", () => {
  const explanation =
    "The model estimate (42%) is below the AI cutoff (62%). No C2PA Content Credentials were found in this image.";
  assert.equal(cardExplanation(explanation, true), "No C2PA Content Credentials were found in this image.");
  assert.equal(cardExplanation(explanation, false), explanation);
  const tooSmall = "Not scored by the image model: the image is smaller than 288 pixels on its shorter side.";
  assert.equal(cardExplanation(tooSmall, true), tooSmall);
});

test("sortRealEyeItems lists text and images in page order within each group", () => {
  const classified = [
    { item_id: "text-1", overall_state: "inconclusive" as const },
    { item_id: "text-2", overall_state: "inconclusive" as const },
    { item_id: "image-1", type: "image" as const, overall_state: "inconclusive" as const },
    { item_id: "text-warning", overall_state: "warning" as const },
  ];
  const skipped = [
    { item_id: "skipped-image", domMarkerId: "m-skipped-image", type: "image" as const, explanation: "Failed" },
    { item_id: "skipped-text", domMarkerId: "m-skipped-text", text: "Short", explanation: "Too short" },
  ];
  // On the page: text-1, image-1, skipped-text, text-2, skipped-image, text-warning.
  const pageOrder = ["m-text-1", "m-image-1", "m-skipped-text", "m-text-2", "m-skipped-image", "m-text-warning"];
  const domMarkers = new Map(classified.map(({ item_id }) => [item_id, `m-${item_id}`]));
  const positions = getPagePositions(pageOrder, domMarkers, skipped);

  const ordered = sortRealEyeItems(classified, skipped, positions);
  assert.deepEqual(
    ordered.map((entry) => (entry.kind === "skipped" ? entry.item.item_id : entry.result.item_id)),
    ["text-warning", "text-1", "image-1", "text-2", "skipped-text", "skipped-image"],
  );
});

test("sortRealEyeItems keeps scan order when page positions are unknown", () => {
  const classified = [
    { item_id: "text", overall_state: "inconclusive" as const },
    { item_id: "image", type: "image" as const, overall_state: "inconclusive" as const },
  ];
  const ordered = sortRealEyeItems(classified, [], new Map([["image", 0]]));
  assert.deepEqual(
    ordered.map((entry) => (entry.kind === "skipped" ? entry.item.item_id : entry.result.item_id)),
    ["image", "text"],
  );
});

test("shorten adds an ellipsis only when it cuts the text", () => {
  assert.equal(shorten("Short caption", 120), "Short caption");
  assert.equal(shorten("x".repeat(120), 120), "x".repeat(120));
  assert.equal(shorten("A long caption that goes on", 12), "A long capt…");
  assert.equal(shorten("Cut at a space here", 10), "Cut at a…");
});

test("imageModelUnavailable is true only when an image has an image model error", () => {
  const result = (type: "text" | "image", status: "completed" | "unsupported" | "error") => ({
    type,
    classifier: { status, estimate_kind: "model_estimate" as const },
  });
  assert.equal(imageModelUnavailable([result("image", "completed"), result("image", "error")]), true);
  assert.equal(imageModelUnavailable([result("image", "unsupported"), result("text", "error")]), false);
  assert.equal(imageModelUnavailable([]), false);
});
