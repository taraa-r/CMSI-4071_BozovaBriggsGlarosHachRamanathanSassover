// Find the images a scan should check. discoverImages runs INSIDE the webpage (passed to
// chrome.scripting.executeScript, which copies only its source), so like the functions in
// extract.ts it is self-contained: its constants and helpers are defined inside it.

import type { ScanMode } from "./popupTypes";

/** An image found in the page: its marker id, its address (null if unreadable) and a description. */
export interface ImageCandidate {
  id: string;
  url: string | null;
  alt: string;
}

/**
 * Find the images to check: on screen (Screen Scan) or in the selection (Selected Content), in
 * page order. Reads only the page's elements; no image is downloaded here.
 *
 * Left out: decorative images (empty alt and no caption), images in navigation, the site's
 * header, footers, forms, buttons, ads and the like, hidden images, images shown smaller than
 * MIN_RENDERED_SIDE, tracking pixels, images with no web address, and repeats of the same address.
 *
 * Side effect: marks each returned image with data-realeye-element-id.
 *
 * @param mode "screen" for images on screen; "selected" for images the selection touches,
 *   including ones scrolled out of view.
 * @param limit Most images to return.
 * @returns The images, first on the page first; none if Selected Content has no selection.
 */
export function discoverImages(mode: ScanMode, limit: number): ImageCandidate[] {
  // Images shown smaller than this on either side are interface graphics, not photos.
  const MIN_RENDERED_SIDE = 32;
  // A tracking pixel's real size is 1 pixel on a side (it may be stretched on the page).
  const TRACKING_PIXEL_SIDE = 1;
  // Longest description kept: enough to fill the result card's 4 lines (the card cuts it there
  // with "…").
  const MAX_DESCRIPTION_CHARS = 300;
  // Marker ids are "realeye-image-" plus random letters and digits.
  const ALPHANUMERIC_RADIX = 36;
  const RANDOM_PREFIX_CHARS = 2; // the "0." in front of Math.random() digits
  const EXCLUDED_SELECTOR =
    "nav, footer, aside, form, button, [role=navigation], [role=banner], " +
    "[role=contentinfo], [role=button], [role=presentation], [role=none], [aria-hidden=true], " +
    "[hidden], .icon, .logo, .avatar, .ads";
  const WEB_ADDRESS = /^https?:/i;

  const selection = mode === "selected" ? window.getSelection() : null;
  const ranges: Range[] = [];
  if (mode === "selected") {
    if (!selection || selection.isCollapsed) return [];
    // Collect every range of the selection.
    for (let index = 0; index < selection.rangeCount; index++) ranges.push(selection.getRangeAt(index));
  }

  // Helpers. Defined inside this function because it is injected into the page (see top of file).

  /**
   * Whether an image is content worth checking (see the list above), in this scan mode.
   * @param image The image.
   * @param caption Its figure's caption, or "".
   * @returns True if it should be checked.
   */
  const isCheckable = (image: HTMLImageElement, caption: string): boolean => {
    // An empty alt marks a decorative image, except for a captioned photo: sites such as the New
    // York Times leave the alt empty because the caption already describes the photo.
    if (image.closest(EXCLUDED_SELECTOR) || (image.getAttribute("alt") === "" && !caption)) return false;
    // Leave out the site's own header (logos, banners), but keep an article's header: news sites
    // such as the New York Times put the lead photo there, next to the headline.
    if (image.closest("header")?.closest("article, main, [role=main]") === null) return false;
    // Allow meaningful photos while leaving out small interface graphics and stretched tracking pixels.
    const rect = image.getBoundingClientRect();
    if (Math.min(rect.width, rect.height) < MIN_RENDERED_SIDE) return false;
    // Screen Scan checks only what's on screen; Selected Content checks every selected image,
    // including ones scrolled out of view.
    const offScreen =
      rect.bottom <= 0 || rect.right <= 0 || rect.top >= window.innerHeight || rect.left >= window.innerWidth;
    if (mode !== "selected" && offScreen) return false;
    if (Math.min(image.naturalWidth, image.naturalHeight) === TRACKING_PIXEL_SIDE) return false;
    return image.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
  };

  /**
   * The address of the image file to download.
   *
   * currentSrc is the file Chrome actually picked from picture/srcset; a plain img the browser
   * hasn't started to download still has its src. A lazy-loaded image out of view has no
   * currentSrc yet, so the largest image its srcset lists is used, or else its src; a placeholder
   * such as a data: URL isn't the real image, so only web addresses count there.
   * @param image The image.
   * @returns The address, or "" if there is none to use.
   */
  const imageSource = (image: HTMLImageElement): string => {
    const chosen =
      image.currentSrc || (!image.srcset && !image.closest("picture") && image.getAttribute("src") ? image.src : "");
    if (chosen) return chosen;

    let best = { url: "", size: 0 };
    // Keep the srcset entry with the largest width or density.
    for (const candidate of image.srcset.split(/,\s+/)) {
      const [address, descriptor = "1x"] = candidate.trim().split(/\s+/);
      const size = Number.parseFloat(descriptor) || 0;
      if (address && size > best.size) best = { url: address, size };
    }
    const fallback = best.url || image.getAttribute("src") || "";
    const resolved =
      fallback && URL.canParse(fallback, document.baseURI) ? new URL(fallback, document.baseURI).href : "";
    return WEB_ADDRESS.test(resolved) ? resolved : "";
  };

  const pageImages = document.images;
  const seen = new Set<string>();
  const images: ImageCandidate[] = [];

  // Check each image in page order until the limit is reached.
  for (let index = 0; index < pageImages.length && images.length < limit; index++) {
    const image = pageImages[index];
    const inSelection = ranges.length === 0 || ranges.some((range) => range.intersectsNode(image));
    const caption = inSelection
      ? (image.closest("figure")?.querySelector("figcaption")?.textContent?.trim() ?? "")
      : "";
    const source = inSelection && isCheckable(image, caption) ? imageSource(image) : "";
    const url = WEB_ADDRESS.test(source) && URL.canParse(source) ? new URL(source) : null;
    if (url) url.hash = "";
    const key = url?.href ?? source;

    // Mark and keep each new image; a repeated address is checked once.
    if (source && !seen.has(key)) {
      seen.add(key);
      const id = `realeye-image-${Math.random().toString(ALPHANUMERIC_RADIX).slice(RANDOM_PREFIX_CHARS)}`;
      image.setAttribute("data-realeye-element-id", id);
      const description = image.alt.trim() || caption;
      const alt =
        description.length <= MAX_DESCRIPTION_CHARS
          ? description
          : `${description.slice(0, MAX_DESCRIPTION_CHARS - 1).trimEnd()}…`;
      images.push({ id, url: url?.href ?? null, alt });
    }
  }

  return images;
}
