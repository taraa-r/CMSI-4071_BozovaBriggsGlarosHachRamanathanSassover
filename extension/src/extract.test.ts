/// <reference types="node" />
import assert from "node:assert/strict";
import test from "node:test";

import { applyRealEyeHighlights, extractSelectedTextBlocks, extractVisibleTextBlocks } from "./extract.ts";
import { discoverImages } from "./imageDiscovery.ts";
import { RESULT_STATUS } from "./resultStatus.ts";

type StyleMap = {
  display?: string;
  visibility?: string;
  opacity?: string;
  clip?: string;
  fontSize?: string;
  outline?: string;
  outlineOffset?: string;
  boxShadow?: string;
};

class FakeElement {
  tagName: string;
  parent: FakeElement | null;
  children: FakeElement[];
  attributes: Map<string, string>;
  private _textContent: string;
  style: StyleMap;
  rect: { top: number; left: number; width: number; height: number; right: number; bottom: number };
  currentSrc = "";
  src = "";
  srcset = "";
  alt = "";
  naturalWidth = 100;
  naturalHeight = 100;
  hidden = false;

  checkVisibility() {
    for (let node: FakeElement | null = this; node; node = node.parent) {
      if (node.style.display === "none" || node.style.visibility === "hidden" || node.style.opacity === "0")
        return false;
    }
    return true;
  }

  prepend(child: FakeElement) {
    child.parent = this;
    this.children.unshift(child);
  }

  focus() {}

  private listeners: Map<string, Array<(event: unknown) => void>> = new Map();

  constructor(tagName: string, parent: FakeElement | null = null, textContent = "") {
    this.tagName = tagName.toLowerCase();
    this.parent = parent;
    this.children = [];
    this.attributes = new Map();
    this._textContent = textContent;
    this.style = {};
    this.rect = { top: 0, left: 0, width: 100, height: 100, right: 100, bottom: 100 };
  }

  get textContent(): string {
    const childText = this.children.map((child) => child.textContent).join("");
    return `${this._textContent ?? ""}${childText}`;
  }

  set textContent(value: string) {
    this._textContent = value;
  }

  /** Add a child at the end, like Node.appendChild. */
  appendChild(child: FakeElement): FakeElement {
    child.parent = this;
    this.children.push(child);
    return child;
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
  }

  removeAttribute(name: string): void {
    this.attributes.delete(name);
  }

  getAttribute(name: string): string | null {
    return this.attributes.get(name) ?? null;
  }

  /** Remember a listener so click() can call it. */
  addEventListener(eventName: string, callback: EventListener): void {
    const callbacks = this.listeners.get(eventName) ?? [];
    callbacks.push(callback as unknown as (event: unknown) => void);
    this.listeners.set(eventName, callbacks);
  }

  /** Call every click listener. */
  click(): void {
    // Run the listeners in the order they were added.
    for (const callback of this.listeners.get("click") ?? []) callback({});
  }

  /** Detach from the parent, like Element.remove. */
  remove(): void {
    // A detached element has nothing to leave.
    if (this.parent) {
      this.parent.children = this.parent.children.filter((child) => child !== this);
      this.parent = null;
    }
  }

  /**
   * A small version of Element.matches: supports comma lists of tags, .classes and [attr] / [attr=value].
   * @param selector The selector.
   * @returns True if this element matches one of the parts.
   */
  matches(selector: string): boolean {
    const selectors = selector
      .split(",")
      .map((part) => part.trim())
      .filter(Boolean);

    return selectors.some((part) => {
      if (part === "") return false;

      // A class selector, an attribute selector, or a tag name.
      if (part.startsWith(".")) {
        return this.classList.includes(part.slice(1));
      }

      // [name] or [name=value]: compare the attribute.
      if (part.startsWith("[")) {
        const attrText = part.slice(1, -1);
        const [name, rawValue] = attrText.split("=");
        if (!name) return false;
        const value = rawValue?.replace(/^['\"]|['\"]$/g, "");
        const attr = this.getAttribute(name);
        return value ? attr === value : attr !== null;
      }

      return this.tagName === part.toLowerCase();
    });
  }

  /** Like Element.closest: this element or the nearest ancestor that matches. */
  closest(selector: string): FakeElement | null {
    let current: FakeElement | null = this;
    // Walk up until a match or the root.
    while (current) {
      if (current.matches(selector)) return current;
      current = current.parent;
    }
    return null;
  }

  /** Like Node.contains: true for this element and any descendant. */
  contains(node: FakeElement | null): boolean {
    if (!node) return false;
    if (node === this) return true;

    const queue: FakeElement[] = [...this.children];
    // Breadth-first search through the descendants.
    while (queue.length > 0) {
      const current = queue.shift()!;
      if (current === node) return true;
      queue.push(...current.children);
    }

    return false;
  }

  /** Like querySelectorAll: every matching element in this subtree, in document order. */
  querySelectorAll(selector: string): FakeElement[] {
    const results: FakeElement[] = [];

    /** Add the element if it matches, then visit its children. */
    const walk = (element: FakeElement): void => {
      // Keep matches in document order.
      if (element.matches(selector)) {
        results.push(element);
      }
      // Visit each child's subtree.
      for (const child of element.children) {
        walk(child);
      }
    };

    walk(this);
    return results;
  }

  querySelector(selector: string): FakeElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  getBoundingClientRect() {
    return this.rect;
  }

  get classList(): string[] {
    const classAttr = this.getAttribute("class") ?? "";
    return classAttr.split(/\s+/).filter(Boolean);
  }

  get parentElement(): FakeElement | null {
    return this.parent;
  }

  getClientRects(): FakeElement["rect"][] {
    return [this.rect];
  }
}

class FakeDocument {
  body: FakeElement;
  baseURI = "https://site.test/article";

  constructor(body: FakeElement) {
    this.body = body;
  }

  get images() {
    return this.body.querySelectorAll("img");
  }

  createElement(tagName: string): FakeElement {
    return new FakeElement(tagName);
  }

  querySelectorAll(selector: string): FakeElement[] {
    return this.body.querySelectorAll(selector);
  }

  querySelector(selector: string): FakeElement | null {
    return this.body.querySelector(selector);
  }
}

/**
 * Install the fake DOM as the global document and window, with an 800x600 viewport.
 * @param root The fake <body>.
 */
function setGlobalDom(root: FakeElement) {
  const document = new FakeDocument(root);
  const HTMLElement = FakeElement;

  Object.assign(globalThis, {
    document,
    HTMLElement,
    CSS: { escape: (value: string) => value },
    window: {
      innerWidth: 800,
      innerHeight: 600,
      scrollX: 0,
      scrollY: 0,
      addEventListener: () => {},
      getComputedStyle: (element: FakeElement) => element.style,
    },
  });
}

test("extractVisibleTextBlocks prefers readable article content and ignores navigation and hidden text", () => {
  const body = new FakeElement("body");
  const nav = new FakeElement("nav");
  nav.textContent = "Home About Contact Blog";
  body.appendChild(nav);

  const main = new FakeElement("main");
  const article = new FakeElement("article");
  const paragraph = new FakeElement("p");
  paragraph.textContent =
    "This article describes a detailed product review with enough substantive context to exceed the minimum threshold for analysis. The passage discusses design, performance, and customer expectations in a realistic way so it can be assessed for authenticity and signal quality.";
  article.appendChild(paragraph);
  main.appendChild(article);
  body.appendChild(main);

  const footer = new FakeElement("footer");
  footer.textContent = "Privacy policy Terms of service";
  body.appendChild(footer);

  const hidden = new FakeElement("p");
  hidden.style.visibility = "hidden";
  hidden.textContent = "This hidden text is not eligible for scanning because it is visually hidden.";
  body.appendChild(hidden);

  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();

  assert.equal(blocks.length, 1);
  assert.ok(blocks[0].text.includes("This article describes a detailed product review"));
  assert.ok(!blocks[0].text.includes("Home About Contact"));
});

test("extractVisibleTextBlocks remains executable after serialization", () => {
  const body = new FakeElement("body");
  const article = new FakeElement("article");
  const paragraph = new FakeElement("p");
  paragraph.textContent =
    "This article is long enough to be sent to the RealEye backend for analysis and is intentionally written to match the minimum valid payload length required by the project contract. It should still be available after serialization because the function is self-contained when injected into the webpage context.";
  article.appendChild(paragraph);
  body.appendChild(article);

  setGlobalDom(body);

  const serializedFunction = extractVisibleTextBlocks.toString();
  const injected = new Function(`return (${serializedFunction})`)();
  const blocks = injected();

  assert.equal(blocks.length, 1);
  assert.ok(blocks[0].text.includes("This article is long enough"));
});

test("injected extraction and highlight functions remain self-contained after serialization", () => {
  const body = new FakeElement("body");
  const article = new FakeElement("article");
  const paragraph = new FakeElement("p");
  paragraph.textContent =
    "This paragraph is long enough to meet the RealEye viewport threshold and is intentionally written so the injected screen scan function can be serialized without any closure dependencies. It deliberately contains enough meaningful content to remain above the minimum text threshold while preserving the same page-scoped extraction logic that the browser injects.";
  article.appendChild(paragraph);
  body.appendChild(article);

  setGlobalDom(body);

  const visibleScan = new Function(`return (${extractVisibleTextBlocks.toString()})`)();
  const blocks = visibleScan();
  assert.equal(blocks.length, 1);

  const highlight = new Function(`return (${applyRealEyeHighlights.toString()})`)();
  assert.doesNotThrow(() =>
    highlight([
      { item_id: "test", domMarkerId: blocks[0].id, appearance: RESULT_STATUS.possible, explanation: "Test warning" },
    ]),
  );
});

test("extractVisibleTextBlocks represents text below the minimum length requirement as skipped", () => {
  const body = new FakeElement("body");
  const paragraph = new FakeElement("p");
  paragraph.textContent = "Too short to scan.";
  body.appendChild(paragraph);

  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].skipped, true);
  assert.equal(blocks[0].skipReason, "too_short");
  assert.equal(blocks[0].skipExplanation, "Too short to analyze");
});

test("extractVisibleTextBlocks deduplicates nested article content", () => {
  const body = new FakeElement("body");
  const article = new FakeElement("article");
  const intro = new FakeElement("p");
  intro.textContent =
    "This is a long substantive paragraph repeated across nested elements so the extraction should keep only one clean content block to avoid sending duplicate text to the backend. This sentence ensures the text stays above the required length threshold for the RealEye API.";
  const wrapper = new FakeElement("section");
  wrapper.appendChild(intro);
  article.appendChild(wrapper);
  body.appendChild(article);

  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();
  assert.equal(blocks.length, 1);
});

test("extractVisibleTextBlocks filters to viewport content and tags the source element", () => {
  const body = new FakeElement("body");
  const article = new FakeElement("article");
  article.rect = { top: 80, left: 20, width: 500, height: 200, right: 520, bottom: 280 };
  const visibleParagraph = new FakeElement("p");
  visibleParagraph.rect = { top: 120, left: 30, width: 440, height: 90, right: 470, bottom: 210 };
  visibleParagraph.textContent =
    "This content is visible within the current browser viewport and long enough to qualify for a meaningful RealEye scan. It should be included in the screen scan because it intersects the active viewing area and not hidden navigation content.";
  const outsideParagraph = new FakeElement("p");
  outsideParagraph.rect = { top: 700, left: 10, width: 300, height: 80, right: 310, bottom: 780 };
  outsideParagraph.textContent =
    "This content is off-screen and should be excluded from the viewport-only extraction because it sits below the currently visible area and does not intersect the user’s viewport.";

  article.appendChild(visibleParagraph);
  article.appendChild(outsideParagraph);
  body.appendChild(article);

  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();
  assert.equal(blocks.length, 1);
  assert.ok(blocks[0].text.includes("visible within the current browser viewport"));
  assert.equal(document.body.querySelectorAll("[data-realeye-element-id]").length, 1);
  const markerId = document.body.querySelector("[data-realeye-element-id]")?.getAttribute("data-realeye-element-id");
  assert.ok(markerId);
});

test("extractVisibleTextBlocks keeps visible text when the parent box is zero-sized but a child is visible", () => {
  const body = new FakeElement("body");
  const article = new FakeElement("article");
  const wrapper = new FakeElement("p");
  wrapper.style.display = "contents";
  wrapper.rect = { top: 0, left: 0, width: 0, height: 0, right: 0, bottom: 0 };

  const inlineText = new FakeElement("span");
  inlineText.rect = { top: 150, left: 40, width: 440, height: 70, right: 480, bottom: 220 };
  inlineText.textContent =
    "This visible article text is rendered by a child span, so the zero-sized parent wrapper must not cause the whole block to be rejected. The viewport detector should still accept the paragraph because its visible descendant intersects the screen.";

  wrapper.appendChild(inlineText);
  article.appendChild(wrapper);
  body.appendChild(article);

  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();
  assert.equal(blocks.length, 1);
  assert.ok(blocks[0].text.includes("This visible article text is rendered by a child span"));
});

test("extractVisibleTextBlocks includes blockquotes and figcaptions without duplicate nested paragraphs", () => {
  const body = new FakeElement("body");
  const article = new FakeElement("article");
  const quote = new FakeElement("blockquote");
  const quoteParagraph = new FakeElement("p");
  quoteParagraph.textContent =
    "A clearly attributed quotation that contains enough substantive wording to qualify as an individual text block. It is nested inside a blockquote and should not be extracted twice.";
  quote.appendChild(quoteParagraph);

  const figure = new FakeElement("figure");
  const caption = new FakeElement("figcaption");
  caption.textContent =
    "This image caption is also eligible text and provides meaningful context for readers while remaining separate from the surrounding article paragraph content.";
  figure.appendChild(caption);

  article.appendChild(quote);
  article.appendChild(figure);
  body.appendChild(article);
  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();
  assert.equal(blocks.filter((block) => block.text.includes("clearly attributed quotation")).length, 1);
  assert.equal(blocks.filter((block) => block.text.includes("image caption is also eligible")).length, 1);
});

test("extractVisibleTextBlocks represents excessively long blocks as skipped", () => {
  const body = new FakeElement("body");
  const paragraph = new FakeElement("p");
  paragraph.textContent = "A".repeat(5001);
  body.appendChild(paragraph);
  setGlobalDom(body);

  const blocks = extractVisibleTextBlocks();
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].skipped, true);
  assert.equal(blocks[0].skipReason, "too_long");
  assert.equal(blocks[0].skipExplanation, "Too long to analyze");
});

test("applyRealEyeHighlights creates only warning overlays and a real backend explanation", () => {
  const body = new FakeElement("body");
  const paragraph = new FakeElement("p");
  paragraph.setAttribute("data-realeye-element-id", "marker-one");
  body.appendChild(paragraph);
  setGlobalDom(body);

  applyRealEyeHighlights([
    {
      item_id: "one",
      domMarkerId: "marker-one",
      appearance: RESULT_STATUS.possible,
      explanation: "Backend explanation text",
    },
  ]);

  assert.equal(body.querySelectorAll('[data-realeye-overlay="true"]').length, 1);
  assert.equal(paragraph.style.outline, `3px solid ${RESULT_STATUS.possible.meterColor}`);

  const openButton = body.querySelectorAll("button").find((button) => button.textContent === "Open Explanation");
  if (!openButton) throw new Error("Open Explanation button was not created");
  openButton.click();

  const explanationPanel = body.querySelector('[data-realeye-explanation="true"]');
  if (!explanationPanel) throw new Error("Explanation panel was not created");
  assert.ok(explanationPanel.textContent.includes("Backend explanation text"));
});

test("individual warning dismissal removes only its overlay and border", () => {
  const body = new FakeElement("body");
  const first = new FakeElement("img");
  const second = new FakeElement("p");
  first.style.outline = "1px dotted blue";
  first.style.outlineOffset = "4px";
  first.setAttribute("data-realeye-element-id", "marker-one");
  second.setAttribute("data-realeye-element-id", "marker-two");
  body.appendChild(first);
  body.appendChild(second);
  setGlobalDom(body);

  const payload = [
    { item_id: "one", domMarkerId: "marker-one", appearance: RESULT_STATUS.strong, explanation: "First" },
    { item_id: "two", domMarkerId: "marker-two", appearance: RESULT_STATUS.possible, explanation: "Second" },
  ];
  applyRealEyeHighlights(payload);
  assert.equal(first.style.outline, `3px solid ${RESULT_STATUS.strong.meterColor}`);

  const dismissButtons = body.querySelectorAll("button").filter((button) => button.textContent === "Dismiss");
  assert.equal(dismissButtons.length, 2);
  dismissButtons[0].click();

  assert.equal(body.querySelectorAll('[data-realeye-overlay="true"]').length, 1);
  assert.equal(first.style.outline, "1px dotted blue");
  assert.equal(first.style.outlineOffset, "4px");
  assert.equal(second.style.outline, `3px solid ${RESULT_STATUS.possible.meterColor}`);
  applyRealEyeHighlights(payload);
  assert.equal(body.querySelectorAll('[data-realeye-overlay="true"]').length, 1);
  applyRealEyeHighlights([]);
  assert.equal(body.querySelectorAll('[data-realeye-overlay="true"]').length, 0);
  assert.equal(second.style.outline, "");
  assert.equal(first.style.outline, "1px dotted blue");
});

test("applying highlights repeatedly does not duplicate warning overlays", () => {
  const body = new FakeElement("body");
  const paragraph = new FakeElement("p");
  paragraph.setAttribute("data-realeye-element-id", "marker-one");
  body.appendChild(paragraph);
  setGlobalDom(body);

  const payload = [
    { item_id: "one", domMarkerId: "marker-one", appearance: RESULT_STATUS.possible, explanation: "Repeated" },
  ];
  applyRealEyeHighlights(payload);
  applyRealEyeHighlights(payload);

  assert.equal(body.querySelectorAll('[data-realeye-overlay="true"]').length, 1);
  assert.equal(body.querySelectorAll("[data-realeye-element-id]").length, 1);
});

test("extractSelectedTextBlocks returns only the active selected text", () => {
  const body = new FakeElement("body");
  const paragraph = new FakeElement("p");
  paragraph.textContent =
    "This paragraph contains selected text and unrelated surrounding text. The selected text itself must be the payload.";
  body.appendChild(paragraph);
  setGlobalDom(body);

  Object.assign(globalThis.window, {
    getSelection: () => ({
      toString: () => "The selected text itself must be the payload.",
      anchorNode: { parentElement: paragraph },
    }),
  });

  const blocks = extractSelectedTextBlocks();
  assert.equal(blocks.length, 1);
  assert.equal(blocks[0].text, "The selected text itself must be the payload.");
  assert.equal(blocks[0].skipped, true);
  assert.equal(blocks[0].skipReason, "too_short");
});

test("extractSelectedTextBlocks splits a selection into paragraphs like Screen Scan", () => {
  const long = (word: string) => `${word} `.repeat(45).trim();
  const body = new FakeElement("body");
  const article = body.appendChild(new FakeElement("article"));
  const first = article.appendChild(new FakeElement("p", null, long("alpha")));
  const nav = article.appendChild(new FakeElement("nav"));
  nav.appendChild(new FakeElement("p", null, long("menu")));
  const item = article.appendChild(new FakeElement("ul")).appendChild(new FakeElement("li"));
  item.appendChild(new FakeElement("p", null, long("beta")));
  const short = article.appendChild(new FakeElement("p", null, "A short paragraph."));
  setGlobalDom(body);

  // The selection covers the whole article. A range part's text is its element's text.
  Object.assign(globalThis.document, {
    createRange: () => {
      let element: FakeElement | null = null;
      return {
        selectNodeContents: (node: FakeElement) => (element = node),
        setStart: () => {},
        setEnd: () => {},
        toString: () => element?.textContent ?? "",
      };
    },
  });
  Object.assign(globalThis.window, {
    getSelection: () => ({
      toString: () => article.textContent,
      rangeCount: 1,
      getRangeAt: () => ({ intersectsNode: () => true, compareBoundaryPoints: () => 0 }),
    }),
  });

  const blocks = extractSelectedTextBlocks();
  const marked = (element: FakeElement) => element.getAttribute("data-realeye-element-id");
  // Navigation is left out, and the paragraph inside the list item is counted once, as the item.
  assert.deepEqual(
    blocks.map((block) => block.id),
    [marked(first), marked(item), marked(short)],
  );
  assert.equal(blocks[0].text, long("alpha"));
  assert.equal(blocks[0].skipped, undefined);
  assert.equal(blocks[2].skipReason, "too_short");
});

function pageImage(parent: FakeElement, path: string) {
  const image = parent.appendChild(new FakeElement("img"));
  image.src = new URL(path, "https://site.test").href;
  image.setAttribute("src", path);
  image.alt = path;
  return image;
}

test("image discovery uses responsive and plain lazy sources and filters decorative, hidden and duplicate images", () => {
  const body = new FakeElement("body");
  const responsive = pageImage(body.appendChild(new FakeElement("picture")), "/fallback.jpg");
  responsive.currentSrc = "https://cdn.test/responsive.webp";
  const lazy = pageImage(body, "/lazy.png");
  pageImage(body, "/lazy.png#duplicate");

  const decorative = pageImage(body, "/decorative.png");
  decorative.setAttribute("alt", "");
  const nav = body.appendChild(new FakeElement("nav"));
  pageImage(nav, "/navigation.jpg");
  pageImage(body.appendChild(new FakeElement("header")), "/site-banner.jpg");
  const article = body.appendChild(new FakeElement("article"));
  const lead = pageImage(article.appendChild(new FakeElement("header")), "/lead-photo.jpg");
  const hidden = body.appendChild(new FakeElement("div"));
  hidden.style.opacity = "0";
  pageImage(hidden, "/hidden.jpg");
  const tracking = pageImage(body, "/tracking.png");
  tracking.naturalWidth = 1;
  const icon = pageImage(body, "/icon.png");
  icon.rect.width = 24;
  const below = pageImage(body, "/offscreen.jpg");
  below.rect.top = 700;
  below.rect.bottom = 800;

  setGlobalDom(body);
  const injected = new Function(`return (${discoverImages.toString()})`)() as typeof discoverImages;
  const candidates = injected("screen", 10);
  assert.deepEqual(
    candidates.map(({ url }) => url),
    ["https://cdn.test/responsive.webp", lazy.src, lead.src],
  );
  assert.equal(candidates[0].id, responsive.getAttribute("data-realeye-element-id"));
  assert.equal(injected("screen", 1).length, 1);
});

test("image discovery keeps a captioned lead photo with an empty alt in an article header", () => {
  const body = new FakeElement("body");
  const header = body.appendChild(new FakeElement("article")).appendChild(new FakeElement("header"));
  const figure = header.appendChild(new FakeElement("figure"));
  const photo = pageImage(figure.appendChild(new FakeElement("picture")), "/lead.jpg");
  photo.currentSrc = "https://cdn.test/lead.jpg";
  photo.alt = "";
  photo.setAttribute("alt", "");
  figure.appendChild(new FakeElement("figcaption", null, "The Speaker walks to a vote."));
  const uncaptioned = pageImage(body.appendChild(new FakeElement("figure")), "/spacer.jpg");
  uncaptioned.alt = "";
  uncaptioned.setAttribute("alt", "");

  setGlobalDom(body);
  assert.deepEqual(discoverImages("screen", 10), [
    {
      id: photo.getAttribute("data-realeye-element-id"),
      url: "https://cdn.test/lead.jpg",
      alt: "The Speaker walks to a vote.",
    },
  ]);
});

test("Selected Content discovers only images intersecting a nonempty selection", () => {
  const body = new FakeElement("body");
  const article = body.appendChild(new FakeElement("article"));
  const selected = pageImage(article, "/selected.jpg");
  const unrelated = pageImage(article, "/unrelated.jpg");
  setGlobalDom(body);
  Object.assign(window, {
    getSelection: () => ({
      isCollapsed: false,
      rangeCount: 1,
      getRangeAt: () => ({ intersectsNode: (node: FakeElement) => node === selected }),
    }),
  });

  assert.deepEqual(
    discoverImages("selected", 10).map(({ url }) => url),
    [selected.src],
  );
  assert.equal(unrelated.getAttribute("data-realeye-element-id"), null);
  Object.assign(window, { getSelection: () => ({ isCollapsed: true, rangeCount: 1 }) });
  assert.deepEqual(discoverImages("selected", 10), []);
});

test("Selected Content keeps selected images that are off screen, including lazy ones not loaded yet", () => {
  const body = new FakeElement("body");
  const article = body.appendChild(new FakeElement("article"));
  const below = (path: string) => {
    const image = pageImage(article, path);
    image.rect.top = 2000;
    image.rect.bottom = 2300;
    return image;
  };
  // Loaded already, so Chrome reports the file it picked.
  const loaded = below("/loaded.jpg");
  loaded.currentSrc = "https://cdn.test/loaded.jpg";
  // Lazy and not loaded: no currentSrc, so the largest srcset image is used.
  const lazy = below("/lazy-small.jpg");
  lazy.srcset = "/lazy-small.jpg 320w, /lazy-large.jpg 1280w, /lazy-medium.jpg 640w";
  // Lazy with a placeholder and no web address: left out.
  const placeholder = below("data:image/gif;base64,R0lGOD");
  placeholder.src = "data:image/gif;base64,R0lGOD";
  placeholder.srcset = "data:image/gif;base64,R0lGOD 1x";
  setGlobalDom(body);
  Object.assign(window, {
    getSelection: () => ({ isCollapsed: false, rangeCount: 1, getRangeAt: () => ({ intersectsNode: () => true }) }),
  });

  assert.deepEqual(
    discoverImages("selected", 10).map(({ url }) => url),
    ["https://cdn.test/loaded.jpg", "https://site.test/lazy-large.jpg"],
  );
  // Screen Scan still leaves out everything off screen.
  assert.deepEqual(discoverImages("screen", 10), []);
});
