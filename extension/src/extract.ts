// Functions that run INSIDE the webpage, not in the popup.
//
// The popup passes each exported function to chrome.scripting.executeScript, which copies only that
// function's source code into the page. So each one must be self-contained: no imports and no use
// of other functions or constants in this file. That is why:
//   - each function defines its own helpers and constants inside itself, and
//   - some helpers (normalizeText, isHiddenElement, ...) are written out again in each function
//     that needs them.
// It is also why the exported functions are longer than other functions: their helpers are inside
// them. Each helper is short.
//
// Screen Scan uses extractVisibleTextBlocks and Selected Content uses extractSelectedTextBlocks.
// applyRealEyeHighlights and clearRealEyeHighlights draw and remove the "Possible AI" outlines.
// Text only for now; images are not extracted yet.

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
 * Selected Content scan: return the text the user has selected as one block.
 *
 * Side effect: marks the element around the selection with data-realeye-element-id, so its
 * result can be outlined later.
 *
 * @returns One block, or none if nothing is selected or the selection is in navigation, a
 *   header, a footer, a form or a button. The block is marked skipped if it is under 200 or
 *   over 5,000 characters (it is not sent to the server).
 */
export function extractSelectedTextBlocks(): ExtractedTextBlock[] {
  // Text length limits, in characters (SRS 5.5.3).
  const MIN_CHARS = 200;
  const MAX_CHARS = 5000;
  // Elements that can hold the selection; the closest one is marked.
  const CONTAINER_SELECTOR = "p, li, blockquote, figcaption, article, main, section, div";
  // Selections inside these are page furniture, not content.
  const EXCLUDED_SELECTOR = "nav, header, footer, aside, form, button";
  // Marker ids are "realeye-" plus 8 random letters and digits.
  const ALPHANUMERIC_RADIX = 36;
  const RANDOM_PREFIX_CHARS = 2; // the "0." in front of Math.random() digits
  const MARKER_RANDOM_CHARS = 8;

  /**
   * Collapse whitespace and non-breaking spaces into single spaces, and trim.
   * @param value The raw text.
   * @returns The normalized text.
   */
  const normalizeText = (value: string): string => value.replace(/\s+/g, " ").replace(/ /g, " ").trim();

  const selection = window.getSelection ? window.getSelection() : null;
  const text = normalizeText(selection?.toString() ?? "");
  if (!text) return [];

  let target: Element | null = null;
  const anchorNode = selection?.anchorNode ?? null;
  // Start from the element where the selection begins and find its content container.
  if (anchorNode) {
    const anchorElement = anchorNode instanceof HTMLElement ? anchorNode : anchorNode.parentElement;
    target = anchorElement?.closest(CONTAINER_SELECTOR) ?? anchorElement;
  }

  if (!target) target = document.body;
  if (!target || (target as HTMLElement).matches?.(EXCLUDED_SELECTOR)) return [];

  const id = `realeye-${Math.random()
    .toString(ALPHANUMERIC_RADIX)
    .slice(RANDOM_PREFIX_CHARS, RANDOM_PREFIX_CHARS + MARKER_RANDOM_CHARS)}`;
  target.setAttribute("data-realeye-element-id", id);

  const block: ExtractedTextBlock = {
    id,
    text,
    selector: target.id ? `#${CSS.escape ? CSS.escape(target.id) : target.id}` : target.tagName.toLowerCase(),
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

  return [block];
}

/**
 * Remove every RealEye outline, label and explanation box from the page.
 *
 * Side effect: changes the page. Outlined elements get back the outline and box shadow they had
 * before RealEye drew on them.
 */
export function clearRealEyeHighlights(): void {
  // Remove the overlays and explanation boxes RealEye added.
  document
    .querySelectorAll('[data-realeye-overlay="true"], [data-realeye-explanation="true"]')
    .forEach((node) => node.remove());
  // Restore the original outline and box shadow of every marked element.
  document.querySelectorAll("[data-realeye-element-id]").forEach((node) => {
    if (!(node instanceof HTMLElement)) return;
    const originalOutline = node.getAttribute("data-realeye-original-outline") ?? "";
    const originalBoxShadow = node.getAttribute("data-realeye-original-box-shadow") ?? "";
    node.style.outline = originalOutline;
    node.style.boxShadow = originalBoxShadow;
  });
}

/**
 * Outline each "warning" item on the page and add its Possible AI label with Open Explanation and
 * Dismiss buttons. Earlier RealEye outlines are removed first, so calling it again doesn't
 * duplicate them.
 *
 * Side effect: changes the page (outlines, overlays, and explanation boxes when a button is
 * clicked). Each outlined element's original outline and box shadow are saved in data attributes.
 *
 * @param highlights The results of the current results page. Each is matched to its element by
 *   domMarkerId (or item_id); only "warning" results are drawn.
 */
export function applyRealEyeHighlights(
  highlights: Array<{
    domMarkerId?: string;
    item_id: string;
    overall_state: string;
    text?: string;
    explanation?: string;
  }>,
): void {
  type Highlight = (typeof highlights)[number];

  // The overlay is never smaller than this, so short elements still have room for the label.
  const MIN_OVERLAY_WIDTH = 40;
  const MIN_OVERLAY_HEIGHT = 28;
  // Overlays and explanation boxes sit above everything on the page.
  const OVERLAY_Z_INDEX = "2147483647";
  const EXPLANATION_Z_INDEX = "2147483648";
  const OUTLINE_GLOW = "0 0 0 6px rgba(243, 163, 58, 0.18)";

  const LABEL_STYLE: Partial<CSSStyleDeclaration> = {
    position: "absolute",
    left: "6px",
    top: "-20px",
    padding: "4px 8px",
    borderRadius: "999px",
    background: "#d76d22",
    color: "#ffffff",
    fontSize: "10px",
    fontWeight: "700",
    letterSpacing: "0.04em",
    textTransform: "uppercase",
    whiteSpace: "nowrap",
  };
  const ACTIONS_STYLE: Partial<CSSStyleDeclaration> = {
    position: "absolute",
    left: "6px",
    top: "calc(100% + 6px)",
    display: "flex",
    gap: "6px",
    flexWrap: "wrap",
  };
  const PILL_BUTTON_STYLE: Partial<CSSStyleDeclaration> = {
    background: "#ffffff",
    color: "#17304c",
    border: "1px solid rgba(23, 48, 76, 0.18)",
    padding: "4px 8px",
    borderRadius: "999px",
    fontSize: "10px",
    fontWeight: "700",
    cursor: "pointer",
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
    fontSize: "12px",
    lineHeight: "1.5",
    fontFamily: "Inter, Segoe UI, sans-serif",
  };
  const EXPLANATION_DISMISS_STYLE: Partial<CSSStyleDeclaration> = {
    marginTop: "10px",
    background: "#edf3fb",
    border: "1px solid rgba(23, 48, 76, 0.12)",
    borderRadius: "999px",
    padding: "6px 10px",
    fontSize: "11px",
    fontWeight: "700",
    cursor: "pointer",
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
   * Same as clearRealEyeHighlights, repeated because this function can't call it (see top of file).
   */
  const clearLocalHighlights = (): void => {
    // Remove the overlays and explanation boxes RealEye added.
    document
      .querySelectorAll('[data-realeye-overlay="true"], [data-realeye-explanation="true"]')
      .forEach((node) => node.remove());
    // Restore the original outline and box shadow of every marked element.
    document.querySelectorAll("[data-realeye-element-id]").forEach((node) => {
      if (!(node instanceof HTMLElement)) return;
      const originalOutline = node.getAttribute("data-realeye-original-outline") ?? "";
      const originalBoxShadow = node.getAttribute("data-realeye-original-box-shadow") ?? "";
      node.style.outline = originalOutline;
      node.style.boxShadow = originalBoxShadow;
    });
  };

  /**
   * Find the marked page element of each highlight.
   * @returns Pairs of element and highlight, in page order.
   */
  const findMatches = (): Array<{ node: Element; highlight: Highlight }> => {
    const matches: Array<{ node: Element; highlight: Highlight }> = [];
    // Look at every element a scan marked and find the highlight that belongs to it.
    document.querySelectorAll("[data-realeye-element-id]").forEach((node) => {
      const markerId = node.getAttribute("data-realeye-element-id");
      if (!markerId) return;

      const match = highlights.find((item) => item.domMarkerId === markerId || item.item_id === markerId);
      if (match) matches.push({ node, highlight: match });
    });
    return matches;
  };

  /**
   * Draw the orange outline on an element, saving its original outline and box shadow first.
   * @param node The element.
   */
  const outlineElement = (node: HTMLElement): void => {
    node.setAttribute("data-realeye-original-outline", node.style.outline || "");
    node.setAttribute("data-realeye-original-box-shadow", node.style.boxShadow || "");
    node.style.outline = "3px solid #d76d22";
    node.style.outlineOffset = "2px";
    node.style.boxShadow = `${node.style.boxShadow ? `${node.style.boxShadow}, ` : ""}${OUTLINE_GLOW}`;
  };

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
    return button;
  };

  /**
   * Show the explanation box for a highlight in the bottom-left corner of the page.
   * @param highlight The highlight whose explanation to show.
   */
  const showExplanation = (highlight: Highlight): void => {
    const explanation = document.createElement("div");
    setStyles(explanation, EXPLANATION_STYLE);
    explanation.setAttribute("data-realeye-explanation", "true");
    explanation.setAttribute("role", "dialog");
    explanation.setAttribute("aria-label", "Possible AI explanation");
    const heading = document.createElement("div");
    heading.textContent = "AI likelihood warning";
    heading.style.fontWeight = "700";
    heading.style.marginBottom = "6px";
    const body = document.createElement("div");
    body.textContent =
      typeof highlight.explanation === "string" && highlight.explanation.trim()
        ? highlight.explanation
        : "No explanation was provided by the analysis service.";
    explanation.appendChild(heading);
    explanation.appendChild(body);
    const dismissBox = document.createElement("button");
    dismissBox.type = "button";
    dismissBox.textContent = "Dismiss";
    setStyles(dismissBox, EXPLANATION_DISMISS_STYLE);
    dismissBox.addEventListener("click", () => explanation.remove());
    explanation.appendChild(dismissBox);
    document.body.appendChild(explanation);
  };

  /**
   * Remove one highlight: its overlay, any open explanation boxes, and its element's outline.
   * @param node The outlined element.
   * @param overlay Its overlay.
   */
  const dismissHighlight = (node: Element, overlay: HTMLElement): void => {
    overlay.remove();
    document.querySelectorAll(`[data-realeye-explanation="true"]`).forEach((panel) => panel.remove());
    // Give the element back its original outline and box shadow.
    if (node instanceof HTMLElement) {
      node.style.outline = node.getAttribute("data-realeye-original-outline") ?? "";
      node.style.outlineOffset = "";
      node.style.boxShadow = node.getAttribute("data-realeye-original-box-shadow") ?? "";
    }
  };

  /**
   * Outline one element and add its overlay with the label and buttons.
   * @param node The element.
   * @param highlight Its highlight.
   */
  const drawHighlight = (node: Element, highlight: Highlight): void => {
    const rect = node.getBoundingClientRect();
    if (!rect) return;

    if (node instanceof HTMLElement) outlineElement(node);

    const overlay = document.createElement("div");
    overlay.setAttribute("data-realeye-overlay", "true");
    setStyles(overlay, {
      position: "fixed",
      left: `${Math.max(0, rect.left)}px`,
      top: `${Math.max(0, rect.top)}px`,
      width: `${Math.max(rect.width, MIN_OVERLAY_WIDTH)}px`,
      height: `${Math.max(rect.height, MIN_OVERLAY_HEIGHT)}px`,
      pointerEvents: "auto",
      border: "2px solid rgba(214, 109, 34, 0.95)",
      borderRadius: "8px",
      background: "rgba(255, 181, 89, 0.08)",
      boxShadow: "0 10px 24px rgba(214, 109, 34, 0.18)",
      zIndex: OVERLAY_Z_INDEX,
    });

    const label = document.createElement("div");
    label.textContent = "Possible AI";
    setStyles(label, LABEL_STYLE);

    const actions = document.createElement("div");
    setStyles(actions, ACTIONS_STYLE);

    const openButton = createPillButton("Open Explanation", "Open explanation for this flagged text");
    openButton.addEventListener("click", () => showExplanation(highlight));

    const dismissButton = createPillButton("Dismiss", "Dismiss this highlight");
    dismissButton.addEventListener("click", () => dismissHighlight(node, overlay));

    actions.appendChild(openButton);
    actions.appendChild(dismissButton);
    overlay.appendChild(label);
    overlay.appendChild(actions);
    document.body.appendChild(overlay);
  };

  clearLocalHighlights();
  // Draw each matched warning; other results get no outline.
  findMatches().forEach(({ node, highlight }) => {
    if (highlight.overall_state === "warning") drawHighlight(node, highlight);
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
