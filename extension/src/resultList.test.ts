/// <reference types="node" />
import assert from "node:assert/strict";
import test from "node:test";

import { getPageHighlightPayload, isActiveScanToken, paginateRealEyeItems, sortRealEyeItems } from "./resultList.ts";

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
    { item_id: "w1", domMarkerId: "m-w1", overall_state: "warning", explanation: "Actual warning explanation" },
  ]);
});

test("isActiveScanToken rejects stale scans after cancellation", () => {
  assert.equal(isActiveScanToken(2, 2), true);
  assert.equal(isActiveScanToken(3, 2), false);
});
