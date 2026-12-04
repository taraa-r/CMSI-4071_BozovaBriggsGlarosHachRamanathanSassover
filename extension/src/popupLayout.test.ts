/// <reference types="node" />
// Checks that the popup keeps its fixed 400px width and 480-520px height.
import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";

import { popupStyles } from "./popupStyles.ts";

test("index HTML establishes popup width before React mounts", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  assert.ok(html.includes("width=400"));
  assert.ok(html.includes("width: 400px"));
  assert.ok(html.includes("max-height: 520px"));
  assert.ok(html.includes("overflow-x: hidden"));
});

test("compact home layout removes oversized descriptions and keeps cards within 520px", () => {
  const popup = readFileSync(new URL("./views/ScanModePicker.tsx", import.meta.url), "utf8");
  assert.ok(popup.includes("What would you like to scan?"));
  assert.ok(popupStyles.includes("min-height: 480px"));
  assert.ok(popupStyles.includes("min-height: 84px"));
  assert.ok(popupStyles.includes(".hero-card p,\n  .hero-card .info-banner"));
});
