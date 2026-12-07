/// <reference types="node" />
import assert from "node:assert/strict";
import test from "node:test";

import { getPageHighlightPayload, paginateRealEyeItems, sortRealEyeItems } from "./resultList.ts";
import { getResultStatus, RESULT_STATUS } from "./resultStatus.ts";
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
    { item_id: "w1", domMarkerId: "m-w1", appearance: RESULT_STATUS.possible, explanation: "Actual warning explanation" },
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
    { item_id: "green", ...modelResult("image", 0.20, 0.6205) },
    { item_id: "red", ...modelResult("text", 0.88, 0.8118) },
    ...Array.from({ length: 15 }, (_, i) => ({
      item_id: `text-${i}`, ...modelResult("text", 0.84, 0.8118),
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
  assert.deepEqual(next.map(({ item_id }) => item_id), ["text-13", "text-14"]);
});
