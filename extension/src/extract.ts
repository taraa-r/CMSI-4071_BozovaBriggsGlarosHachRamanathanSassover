// Functions that run INSIDE the webpage, not in the popup.
//
// The popup passes each exported function to chrome.scripting.executeScript, which copies only that
// function's source code into the page. So each one must be self-contained: no imports and no use
// of other functions or constants in this file. That is why:
//   - each function defines its own helpers and constants inside itself, and
//   - some helpers (normalizeText, isHiddenElement, ...) are written out again in each function
//     that needs them.
// It is also why the exported functions are longer than other functions: their helpers, constants
// and style settings are inside them. Each helper is short.
//
// Screen Scan uses extractVisibleTextBlocks and Selected Content uses extractSelectedTextBlocks.
// applyRealEyeHighlights draws and removes webpage warning outlines. getMarkedElementOrder gives
// the page order of the scanned text and images (images are found by imageDiscovery.ts).

/** One piece of page text found by a scan. `id` is also set on the element as data-realeye-element-id. */
export interface ExtractedTextBlock {
  id: string;
  text: string;
  selector: string;
  skipped?: boolean;
  skipReason?: "too_short" | "too_long";
  skipExplanation?: string;
}

/**
 * Return the data-realeye-element-id of every element the scan marked (text blocks and images),
 * in the order the elements appear on the page.
 *
 * @returns The marker ids, first on the page first.
 */
export function getMarkedElementOrder(): string[] {
  return Array.from(
    document.querySelectorAll("[data-realeye-element-id]"),
    (node) => node.getAttribute("data-realeye-element-id") ?? "",
  );
}

/**
 * Selected Content scan: split the selected text into blocks the way Screen Scan does, one per
 * paragraph, list item, quote or caption the selection touches, using only the selected part of
 * each. A selection that touches none of those (such as text in a plain div) is one block.
 *
 * Side effect: marks each block's element with data-realeye-element-id, so its result can be
 * outlined later.
 *
 * @returns The blocks, in page order, or none if nothing is selected. Selections in navigation,
 *   a header, a footer, a form or a button are left out. A block is marked skipped if it is under
 *   200 or over 5,000 characters (it is not sent to the server).
 */
export function extractSelectedTextBlocks(): ExtractedTextBlock[] {
  // Text length limits, in characters (SRS 5.5.3).
  const MIN_CHARS = 200;
  const MAX_CHARS = 5000;
  // Elements that become text blocks, as in Screen Scan.
  const BLOCK_SELECTOR = "p, li, blockquote, figcaption";
  // Elements that can hold a selection that touches no block; the closest one is marked.
  const CONTAINER_SELECTOR = "p, li, blockquote, figcaption, article, main, section, div";
  // Selections inside these are page furniture, not content.
  const EXCLUDED_SELECTOR = "nav, header, footer, aside, form, button";
  // Range.compareBoundaryPoints modes.
  const START_TO_START = 0;
  const END_TO_END = 2;
  // Marker ids are "realeye-" plus 8 random letters and digits.
  const ALPHANUMERIC_RADIX = 36;
  const RANDOM_PREFIX_CHARS = 2; // the "0." in front of Math.random() digits
  const MARKER_RANDOM_CHARS = 8;

  // Helpers. Defined inside this function because it is injected into the page (see top of file).

  /**
   * Collapse whitespace and non-breaking spaces into single spaces, and trim.
   * @param value The raw text.
   * @returns The normalized text.
   */
  const normalizeText = (value: string): string => value.replace(/\s+/g, " ").replace(/ /g, " ").trim();

  /**
   * The part of an element's text that a selection range covers.
   * @param range The selection range.
   * @param element The element.
   * @returns The covered text.
   */
  const selectedPart = (range: Range, element: Element): string => {
    const part = document.createRange();
    part.selectNodeContents(element);
    // Start where the selection starts, if that is inside the element.
    if (range.compareBoundaryPoints(START_TO_START, part) > 0) part.setStart(range.startContainer, range.startOffset);
    // End where the selection ends, if that is inside the element.
    if (range.compareBoundaryPoints(END_TO_END, part) < 0) part.setEnd(range.endContainer, range.endOffset);
    return part.toString();
  };

  /**
   * Mark an element and make its block, marked skipped if the text is too short or too long.
   * @param element The element.
   * @param text Its normalized selected text.
   * @returns The block.
   */
  const makeBlock = (element: Element, text: string): ExtractedTextBlock => {
    const id = `realeye-${Math.random()
      .toString(ALPHANUMERIC_RADIX)
      .slice(RANDOM_PREFIX_CHARS, RANDOM_PREFIX_CHARS + MARKER_RANDOM_CHARS)}`;
    element.setAttribute("data-realeye-element-id", id);

    const block: ExtractedTextBlock = {
      id,
      text,
      selector: element.id ? `#${CSS.escape ? CSS.escape(element.id) : element.id}` : element.tagName.toLowerCase(),
    };

    // Text outside the length limits is shown as skipped instead of being sent.
    if (text.length < MIN_CHARS) {
      block.skipped = true;
      block.skipReason = "too_short";
      block.skipExplanation = "Too short to analyze";
    } else if (text.length > MAX_CHARS) {
      block.skipped = true;
      block.skipReason = "too_long";
      block.skipExplanation = "Too long to analyze";
    }

    return block;
  };

  const selection = window.getSelection ? window.getSelection() : null;
  const text = normalizeText(selection?.toString() ?? "");
  if (!selection || !text) return [];

  const ranges: Range[] = [];
  // Collect every range of the selection.
  for (let index = 0; index < (selection.rangeCount ?? 0); index += 1) ranges.push(selection.getRangeAt(index));

  const blocks: ExtractedTextBlock[] = [];
  const blockElements: Element[] = [];
  // One block per paragraph, list item, quote or caption the selection touches, in page order.
  // An element inside an earlier block is part of it, so it isn't counted twice.
  for (const element of ranges.length > 0 ? Array.from(document.querySelectorAll(BLOCK_SELECTOR)) : []) {
    if (element.closest(EXCLUDED_SELECTOR) || blockElements.some((block) => block.contains(element))) continue;
    const touching = ranges.filter((range) => range.intersectsNode(element));
    const blockText = normalizeText(touching.map((range) => selectedPart(range, element)).join(" "));
    if (!blockText) continue;
    blockElements.push(element);
    blocks.push(makeBlock(element, blockText));
  }
  if (blocks.length > 0) return blocks;

  // The selection touches no block: it is one block, marked on the element where it starts.
  let target: Element | null = null;
  const anchorNode = selection.anchorNode ?? null;
  if (anchorNode) {
    const anchorElement = anchorNode instanceof HTMLElement ? anchorNode : anchorNode.parentElement;
    target = anchorElement?.closest(CONTAINER_SELECTOR) ?? anchorElement;
  }

  if (!target) target = document.body;
  if (!target || (target as HTMLElement).matches?.(EXCLUDED_SELECTOR)) return [];

  return [makeBlock(target, text)];
}

/**
 * Replace the inline warnings in the page with the ones for the current results page, or clear
 * them all with an empty list. Each warning outlines its element and adds a floating panel with
 * its label and Open Explanation and Dismiss buttons.
 *
 * Side effects: changes the page. Removes the overlays, explanation boxes and outlines from the
 * last call (restoring the elements' own outlines), then adds new ones, with scroll and resize
 * listeners that keep each overlay on its element. Stores those listeners' AbortController on
 * window.realEyeHighlightListeners, so the next call can remove them. A dismissed warning is
 * remembered on its element (data-realeye-dismissed-item) and not drawn again.
 *
 * @param highlights One entry per warning to draw: the marker of its element, its item id, how
 *   it looks, and its explanation.
 */
export function applyRealEyeHighlights(
  highlights: Array<{
    domMarkerId: string;
    item_id: string;
    appearance: { label: string; icon: string; color: string; meterColor: string; background: string };
    explanation: string;
  }>,
): void {
  type Highlight = (typeof highlights)[number];

  // The overlay is never smaller than this, so short elements still have room for the label.
  const MIN_OVERLAY_WIDTH = 40;
  const MIN_OVERLAY_HEIGHT = 28;
  // Overlays and explanation boxes sit above everything on the page.
  const OVERLAY_Z_INDEX = "2147483647";
  const EXPLANATION_Z_INDEX = "2147483648";
  const page = window as Window & { realEyeHighlightListeners?: AbortController };
  page.realEyeHighlightListeners?.abort();
  const listeners = new AbortController();
  page.realEyeHighlightListeners = listeners;

  // The label and buttons share one white floating panel. It sits in the bottom-left corner of
  // the highlighted block so the start of the text (which the results panel quotes) stays readable.
  const PANEL_STYLE: Partial<CSSStyleDeclaration> = {
    position: "absolute",
    left: "6px",
    background: "#ffffff",
    border: "1px solid rgba(18, 38, 63, 0.08)",
    borderRadius: "14px",
    padding: "6px 8px 8px",
    boxShadow: "0 1px 2px rgba(15, 33, 52, 0.06), 0 8px 24px rgba(15, 33, 52, 0.18)",
    pointerEvents: "auto",
  };
  // Space between the panel and the block's bottom edge.
  const PANEL_INSET = 6;
  // Space below the block when the panel does not fit inside, clearing the 3px outline drawn 2px outside it.
  const PANEL_GAP = 10;
  const LABEL_STYLE: Partial<CSSStyleDeclaration> = {
    display: "inline-block",
    padding: "4px 8px",
    borderRadius: "999px",
    fontSize: "13px",
    fontWeight: "700",
    letterSpacing: "0.04em",
    whiteSpace: "nowrap",
  };
  const ACTIONS_STYLE: Partial<CSSStyleDeclaration> = {
    marginTop: "6px",
    display: "flex",
    gap: "8px",
    flexWrap: "wrap",
  };
  const PILL_BUTTON_STYLE: Partial<CSSStyleDeclaration> = {
    background: "#ffffff",
    color: "#17304c",
    border: "2px solid #93a5bd",
    boxShadow: "0 1px 3px rgba(15, 33, 52, 0.16), 0 4px 10px rgba(15, 33, 52, 0.26)",
    padding: "7px 14px",
    borderRadius: "999px",
    fontSize: "13px",
    minHeight: "32px",
    fontWeight: "700",
    cursor: "pointer",
  };
  const PILL_BUTTON_HOVER_STYLE: Partial<CSSStyleDeclaration> = {
    background: "#dbe7ff",
    borderColor: "#1d5ef0",
  };
  const EXPLANATION_STYLE: Partial<CSSStyleDeclaration> = {
    position: "fixed",
    left: "12px",
    bottom: "12px",
    width: "260px",
    maxWidth: "calc(100vw - 24px)",
    background: "#ffffff",
    border: "1px solid rgba(23, 48, 76, 0.16)",
    borderRadius: "12px",
    boxShadow: "0 18px 30px rgba(15, 33, 52, 0.15)",
    padding: "12px",
    zIndex: EXPLANATION_Z_INDEX,
    color: "#17304c",
    fontSize: "15px",
    lineHeight: "1.5",
    fontFamily: "Inter, Segoe UI, sans-serif",
  };

  /**
   * Set several inline styles, in order.
   * @param element The element to style.
   * @param styles The style properties and values.
   */
  const setStyles = (element: HTMLElement, styles: Partial<CSSStyleDeclaration>): void => {
    Object.assign(element.style, styles);
  };

  /**
   * Put back an element's own outline, saved when its warning was drawn.
   * @param node The element; nothing happens if RealEye didn't outline it.
   */
  function restoreOutline(node: HTMLElement) {
    const outline = node.getAttribute("data-realeye-original-outline");
    if (outline === null) return;
    node.style.outline = outline;
    node.style.outlineOffset = node.getAttribute("data-realeye-original-outline-offset") ?? "";
    node.removeAttribute("data-realeye-original-outline");
    node.removeAttribute("data-realeye-original-outline-offset");
  }

  // Remove what the last call drew.
  document
    .querySelectorAll('[data-realeye-overlay="true"], [data-realeye-explanation="true"]')
    .forEach((node) => node.remove());
  document.querySelectorAll("[data-realeye-original-outline]").forEach((node) => {
    if (node instanceof HTMLElement) restoreOutline(node);
  });

  const byMarker = new Map(highlights.map((highlight) => [highlight.domMarkerId, highlight]));

  /**
   * Create a small rounded button like those on the overlay.
   * @param text The button text.
   * @param ariaLabel What screen readers say for the button.
   * @returns The button (not yet in the page).
   */
  const createPillButton = (text: string, ariaLabel: string): HTMLButtonElement => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.setAttribute("aria-label", ariaLabel);
    setStyles(button, PILL_BUTTON_STYLE);
    // Inline styles cannot use :hover, so swap in the popup's blue hover colors by hand.
    button.addEventListener("mouseenter", () => setStyles(button, PILL_BUTTON_HOVER_STYLE));
    button.addEventListener("mouseleave", () =>
      setStyles(button, { background: PILL_BUTTON_STYLE.background, borderColor: "#93a5bd" }),
    );
    return button;
  };

  /**
   * Show the explanation box for a highlight in the bottom-left corner of the page, and move
   * keyboard focus to its Dismiss button.
   * @param highlight The highlight whose explanation to show.
   * @param trigger The button that opened it; focus returns there when it is dismissed.
   */
  const showExplanation = (highlight: Highlight, trigger: HTMLButtonElement): void => {
    const explanation = document.createElement("div");
    setStyles(explanation, EXPLANATION_STYLE);
    explanation.setAttribute("data-realeye-explanation", "true");
    explanation.setAttribute("role", "dialog");
    explanation.setAttribute("aria-label", highlight.appearance.label);
    const heading = document.createElement("div");
    heading.textContent = highlight.appearance.label;
    heading.style.fontWeight = "700";
    heading.style.marginBottom = "6px";
    const body = document.createElement("div");
    body.textContent =
      typeof highlight.explanation === "string" && highlight.explanation.trim()
        ? highlight.explanation
        : "No explanation was provided by the analysis service.";
    explanation.appendChild(heading);
    explanation.appendChild(body);
    // Same look as the Open Explanation and Dismiss buttons on the highlight.
    const dismissBox = createPillButton("Dismiss", "Close this explanation");
    dismissBox.style.marginTop = "10px";
    dismissBox.addEventListener("click", () => {
      explanation.remove();
      trigger.focus();
    });
    explanation.appendChild(dismissBox);
    document.body.appendChild(explanation);
    dismissBox.focus();
  };

  /**
   * Outline an element and add its warning overlay, which follows the element as the page
   * scrolls or resizes until it is dismissed or the next call replaces it.
   * @param node The element to outline.
   * @param highlight Its warning.
   */
  function drawHighlight(node: HTMLElement, highlight: Highlight) {
    const { color, meterColor, background, label: statusLabel, icon } = highlight.appearance;
    node.setAttribute("data-realeye-original-outline", node.style.outline || "");
    node.setAttribute("data-realeye-original-outline-offset", node.style.outlineOffset || "");
    node.style.outline = `3px solid ${meterColor}`;
    node.style.outlineOffset = "2px";

    const overlay = document.createElement("div");
    overlay.setAttribute("data-realeye-overlay", "true");
    setStyles(overlay, {
      position: "fixed",
      pointerEvents: "none",
      border: `2px solid ${meterColor}`,
      borderRadius: "8px",
      zIndex: OVERLAY_Z_INDEX,
    });

    const label = document.createElement("div");
    label.textContent = statusLabel;
    const symbol = document.createElement("span");
    symbol.textContent = `${icon} `;
    symbol.setAttribute("aria-hidden", "true");
    label.prepend(symbol);
    setStyles(label, { ...LABEL_STYLE, background, color, border: `2px solid ${color}` });

    const actions = document.createElement("div");
    setStyles(actions, ACTIONS_STYLE);

    const openButton = createPillButton("Open Explanation", "Open explanation for this warning");
    openButton.addEventListener("click", () => {
      document.querySelector('[data-realeye-explanation="true"]')?.remove();
      showExplanation(highlight, openButton);
    });
    const dismissButton = createPillButton("Dismiss", "Dismiss this highlight");
    const positionListeners = new AbortController();
    listeners.signal.addEventListener("abort", () => positionListeners.abort(), { once: true });
    dismissButton.addEventListener("click", () => {
      overlay.remove();
      positionListeners.abort();
      document.querySelector('[data-realeye-explanation="true"]')?.remove();
      restoreOutline(node);
      node.setAttribute("data-realeye-dismissed-item", highlight.item_id);
    });

    actions.appendChild(openButton);
    actions.appendChild(dismissButton);
    const panel = document.createElement("div");
    setStyles(panel, PANEL_STYLE);
    panel.appendChild(label);
    panel.appendChild(actions);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);

    /** Place the overlay over the visible part of the element, and its panel inside or below it. */
    function positionOverlay() {
      const rect = node.getBoundingClientRect();
      const right = Math.min(rect.right, window.innerWidth);
      const bottom = Math.min(rect.bottom, window.innerHeight);
      const left = Math.max(0, rect.left);
      const top = Math.max(0, rect.top);
      overlay.hidden = right <= left || bottom <= top;
      setStyles(overlay, {
        left: `${left}px`,
        top: `${top}px`,
        width: `${Math.max(right - left, MIN_OVERLAY_WIDTH)}px`,
        height: `${Math.max(bottom - top, MIN_OVERLAY_HEIGHT)}px`,
      });
      // Inside the bottom-left corner of the visible part of the block; just below it if the
      // block is too short to hold the panel.
      const fitsInside = bottom - top >= panel.offsetHeight + PANEL_INSET * 2;
      setStyles(
        panel,
        fitsInside
          ? { top: "auto", bottom: `${PANEL_INSET}px` }
          : { top: `calc(100% + ${PANEL_GAP}px)`, bottom: "auto" },
      );
    }
    positionOverlay();
    window.addEventListener("scroll", positionOverlay, { capture: true, signal: positionListeners.signal });
    window.addEventListener("resize", positionOverlay, { signal: positionListeners.signal });
  }

  if (byMarker.size === 0) return;
  // Draw each marked element's warning, unless the user dismissed it.
  document.querySelectorAll("[data-realeye-element-id]").forEach((node) => {
    if (!(node instanceof HTMLElement)) return;
    const highlight = byMarker.get(node.getAttribute("data-realeye-element-id") ?? "");
    if (highlight && node.getAttribute("data-realeye-dismissed-item") !== highlight.item_id) {
      drawHighlight(node, highlight);
    }
  });
}

/**
 * Screen Scan: return the text blocks (paragraphs, list items, quotes, captions) visible in the viewport.
 *
 * Navigation, headers, footers, ads and hidden text are left out, and nested blocks are counted
 * once. Blocks under 200 or over 5,000 characters are returned marked skipped.
 *
 * Side effect: removes the markers of earlier scans, then marks each returned block's element
 * with data-realeye-element-id, so its result can be outlined later.
 *
 * @returns The blocks, in page order (preferred content areas such as <article> first).
 */
export function extractVisibleTextBlocks(): ExtractedTextBlock[] {
  // Text length limits, in characters (SRS 5.5.3).
  const MIN_CHARS = 200;
  const MAX_CHARS = 5000;
  // Elements that become text blocks.
  const BLOCK_SELECTOR = "p, li, blockquote, figcaption";
  // Elements that never hold readable text.
  const NON_TEXT_SELECTOR =
    "script, style, noscript, svg, iframe, textarea, input, select, option, img, picture, video, audio, canvas, object, embed";
  // Page furniture: text inside these is not scanned.
  const EXCLUDED_SELECTOR = [
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    ".nav",
    ".navbar",
    ".menu",
    ".sidebar",
    ".breadcrumb",
    ".footer",
    ".header",
    ".ads",
    ".cookie",
    ".share",
    ".social",
  ].join(", ");
  // Main content areas, searched first.
  const PREFERRED_ROOT_SELECTOR = [
    "article",
    "main",
    "[role='main']",
    ".article",
    ".entry-content",
    ".post-content",
    ".content",
    ".story",
    "section",
  ].join(", ");
  // A selector lists at most this many of an element's classes.
  const MAX_SELECTOR_CLASSES = 3;
  // Marker ids are "realeye-" plus 8 random letters and digits.
  const ALPHANUMERIC_RADIX = 36;
  const RANDOM_PREFIX_CHARS = 2; // the "0." in front of Math.random() digits
  const MARKER_RANDOM_CHARS = 8;

  // Helpers. Defined inside this function because it is injected into the page (see top of file).

  /**
   * Collapse whitespace and non-breaking spaces into single spaces, and trim.
   * @param value The raw text.
   * @returns The normalized text.
   */
  const normalizeText = (value: string): string => value.replace(/\s+/g, " ").replace(/ /g, " ").trim();

  /**
   * Describe an element as a short CSS selector: its id, or its tag and first classes.
   * @param element The element.
   * @returns A selector such as "#intro" or "p.lead.big".
   */
  const buildSelector = (element: Element): string => {
    if (element.id) return `#${CSS.escape ? CSS.escape(element.id) : element.id}`;

    const tag = element.tagName.toLowerCase();
    const className = element.getAttribute("class");
    // Add up to MAX_SELECTOR_CLASSES classes after the tag.
    if (className && className.trim()) {
      const classes = className
        .split(/\s+/)
        .filter(Boolean)
        .slice(0, MAX_SELECTOR_CLASSES)
        .map((value) => `.${value}`)
        .join("");
      return `${tag}${classes}`;
    }

    return tag;
  };

  /**
   * Check whether a rectangle has a size and overlaps the viewport.
   * @param rect The rectangle.
   * @returns True if any part of it is on screen.
   */
  const rectIsOnScreen = (rect: DOMRect): boolean =>
    rect.width > 0 &&
    rect.height > 0 &&
    rect.bottom > 0 &&
    rect.top < window.innerHeight &&
    rect.right > 0 &&
    rect.left < window.innerWidth;

  /**
   * Check whether any of an element's layout boxes is on screen.
   * @param rects The element's client rects.
   * @returns True if one of them is on screen.
   */
  const rectsIntersectViewport = (rects: ArrayLike<DOMRect>): boolean => {
    if (!rects || typeof rects.length !== "number") return false;

    let visible = false;
    // Check each box until one is on screen.
    for (let index = 0; index < rects.length && !visible; index += 1) {
      const rect = rects[index];
      visible = Boolean(rect) && rectIsOnScreen(rect);
    }

    return visible;
  };

  /**
   * Check whether an element, or one of its descendants, is in the viewport. Descendants count
   * because a zero-size wrapper (such as display: contents) can hold visible text.
   * @param element The element.
   * @returns True if it is at least partly on screen.
   */
  const intersectsViewport = (element: Element): boolean => {
    if (!(element instanceof HTMLElement)) return false;

    // Inline elements can have several boxes; check them first.
    if (element.getClientRects && rectsIntersectViewport(element.getClientRects())) {
      return true;
    }

    const rect = element.getBoundingClientRect();
    // Otherwise use the element's overall box.
    if (rect && rectIsOnScreen(rect)) {
      return true;
    }

    return Array.from(element.children).some((child) => intersectsViewport(child));
  };

  /**
   * Check whether an element or any ancestor is hidden (display, visibility, opacity, clip,
   * zero font size, or aria-hidden).
   * @param element The element.
   * @returns True if the element can't be seen.
   */
  const isHiddenElement = (element: Element): boolean => {
    let current: Element | null = element;
    let hidden = false;

    // Walk up from the element to the root, stopping at the first hidden one.
    while (current && !hidden) {
      // Only HTML elements have computed styles worth checking.
      if (current instanceof HTMLElement) {
        const style = window.getComputedStyle(current);
        hidden =
          style.display === "none" ||
          style.visibility === "hidden" ||
          style.opacity === "0" ||
          style.clip === "rect(0, 0, 0, 0)" ||
          style.fontSize === "0px" ||
          current.getAttribute("aria-hidden") === "true";
      }

      current = current.parentElement;
    }

    return hidden;
  };

  /**
   * Check whether an element is inside navigation, a header, a footer, ads, or similar.
   * @param element The element.
   * @returns True if it is.
   */
  const hasExcludedAncestor = (element: Element): boolean => element.closest(EXCLUDED_SELECTOR) !== null;

  /**
   * Find the page's main content areas, or the whole body if it has none.
   * @returns The elements to search first.
   */
  const getCandidateRoots = (): Element[] => {
    const preferred = Array.from(document.querySelectorAll(PREFERRED_ROOT_SELECTOR));
    // Fall back to the whole page when there is no recognizable content area.
    if (preferred.length > 0) {
      return preferred;
    }

    return document.body ? [document.body] : [];
  };

  /**
   * Check whether an element can be a text block: real text, not page furniture, not hidden,
   * and on screen.
   * @param candidate The element.
   * @returns True if it qualifies.
   */
  const isEligible = (candidate: Element): boolean =>
    !candidate.matches(NON_TEXT_SELECTOR) &&
    !hasExcludedAncestor(candidate) &&
    !isHiddenElement(candidate) &&
    intersectsViewport(candidate);

  /**
   * Check whether an element is inside one that is already a block, so its text isn't counted twice.
   * @param candidate The element.
   * @param blocks The blocks found so far.
   * @returns True if an earlier block contains it.
   */
  const isInsideBlock = (candidate: Element, blocks: ExtractedTextBlock[]): boolean =>
    blocks.some((existing) => {
      const existingNode = document.querySelector(`[data-realeye-element-id="${existing.id}"]`);
      return existingNode?.contains(candidate) === true;
    });

  /**
   * Make the block for an element, marked skipped if the text is too short or too long.
   * @param markerId The element's data-realeye-element-id.
   * @param text Its normalized text.
   * @param candidate The element.
   * @returns The block.
   */
  const makeBlock = (markerId: string, text: string, candidate: Element): ExtractedTextBlock => {
    // Text outside the length limits is shown as skipped instead of being sent.
    if (text.length < MIN_CHARS) {
      return {
        id: markerId,
        text,
        selector: buildSelector(candidate),
        skipped: true,
        skipReason: "too_short",
        skipExplanation: "Too short to analyze",
      };
    } else if (text.length > MAX_CHARS) {
      return {
        id: markerId,
        text,
        selector: buildSelector(candidate),
        skipped: true,
        skipReason: "too_long",
        skipExplanation: "Too long to analyze",
      };
    }

    return {
      id: markerId,
      text,
      selector: buildSelector(candidate),
    };
  };

  // Candidates in the main content areas come first, then the rest of the page.
  const candidates = getCandidateRoots().flatMap((root) => Array.from(root.querySelectorAll(BLOCK_SELECTOR)));
  const fallback = Array.from(document.querySelectorAll(BLOCK_SELECTOR)).filter((node) => !candidates.includes(node));

  // Remove the markers of earlier scans.
  document.querySelectorAll("[data-realeye-element-id]").forEach((node) => {
    node.removeAttribute("data-realeye-element-id");
  });

  const blocks: ExtractedTextBlock[] = [];

  // Make a block from each eligible element with text that isn't inside an earlier block.
  for (const candidate of [...candidates, ...fallback]) {
    const text = isEligible(candidate) ? normalizeText(candidate.textContent ?? "") : "";

    // Mark the element so its result can be outlined later.
    if (text && !isInsideBlock(candidate, blocks)) {
      const markerId = `realeye-${Math.random()
        .toString(ALPHANUMERIC_RADIX)
        .slice(RANDOM_PREFIX_CHARS, RANDOM_PREFIX_CHARS + MARKER_RANDOM_CHARS)}`;
      candidate.setAttribute("data-realeye-element-id", markerId);
      blocks.push(makeBlock(markerId, text, candidate));
    }
  }

  return blocks;
}
