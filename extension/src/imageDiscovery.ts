import type { ScanMode } from "./popupTypes";

export interface ImageCandidate {
  id: string;
  url: string | null;
  alt: string;
}

/** Runs in the page via Chrome scripting. Reads element metadata without fetching any images. */
export function discoverImages(mode: ScanMode, limit: number): ImageCandidate[] {
  const selection = mode === "selected" ? window.getSelection() : null;
  const ranges: Range[] = [];
  if (mode === "selected") {
    if (!selection || selection.isCollapsed) return [];
    for (let index = 0; index < selection.rangeCount; index++) ranges.push(selection.getRangeAt(index));
  }

  const excluded =
    "nav, footer, aside, form, button, [role=navigation], [role=banner], " +
    "[role=contentinfo], [role=button], [role=presentation], [role=none], [aria-hidden=true], " +
    "[hidden], .icon, .logo, .avatar, .ads";
  const seen = new Set<string>();
  const images: ImageCandidate[] = [];

  for (const image of document.images) {
    if (images.length >= limit) break;
    if (ranges.length > 0 && !ranges.some((range) => range.intersectsNode(image))) continue;
    // An empty alt marks a decorative image, except for a captioned photo: sites such as the New
    // York Times leave the alt empty because the caption already describes the photo.
    const caption = image.closest("figure")?.querySelector("figcaption")?.textContent?.trim() ?? "";
    if (image.closest(excluded) || (image.getAttribute("alt") === "" && !caption)) continue;
    // Leave out the site's own header (logos, banners), but keep an article's header: news sites
    // such as the New York Times put the lead photo there, next to the headline.
    if (image.closest("header")?.closest("article, main, [role=main]") === null) continue;
    // Allow meaningful photos while leaving out small interface graphics and stretched tracking pixels.
    const rect = image.getBoundingClientRect();
    if (Math.min(rect.width, rect.height) < 32) continue;
    // Screen Scan checks only what's on screen; Selected Content checks every selected image,
    // including ones scrolled out of view.
    const offScreen =
      rect.bottom <= 0 || rect.right <= 0 || rect.top >= window.innerHeight || rect.left >= window.innerWidth;
    if (mode !== "selected" && offScreen) continue;
    if (Math.min(image.naturalWidth, image.naturalHeight) === 1) continue;
    if (!image.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) continue;

    // currentSrc is the resource Chrome actually selected from picture/srcset. A plain lazy img
    // can still have only src when the browser hasn't started its download.
    let source =
      image.currentSrc ||
      (!image.srcset && !image.closest("picture") && image.getAttribute("src") ? image.src : "");
    // A lazy-loaded image out of view has no currentSrc yet, because Chrome hasn't downloaded it.
    // Use the largest image its srcset lists, or else its src; a placeholder such as a data: URL
    // isn't the real image, so only web addresses count.
    if (!source) {
      let best = { url: "", size: 0 };
      for (const candidate of image.srcset.split(/,\s+/)) {
        const [address, descriptor = "1x"] = candidate.trim().split(/\s+/);
        const size = Number.parseFloat(descriptor) || 0;
        if (address && size > best.size) best = { url: address, size };
      }
      const fallback = best.url || image.getAttribute("src") || "";
      const resolved = fallback && URL.canParse(fallback, document.baseURI) ? new URL(fallback, document.baseURI).href : "";
      source = /^https?:/i.test(resolved) ? resolved : "";
    }
    if (!source) continue;
    const url = /^https?:/i.test(source) && URL.canParse(source) ? new URL(source) : null;
    if (url) url.hash = "";
    const key = url?.href ?? source;
    if (seen.has(key)) continue;
    seen.add(key);

    const id = `realeye-image-${Math.random().toString(36).slice(2)}`;
    image.setAttribute("data-realeye-element-id", id);
    // Keep enough of a long description to fill the result card's 4 lines (the card cuts it
    // there with "…"), ending with an ellipsis if it's cut here.
    const description = image.alt.trim() || caption;
    const alt = description.length <= 300 ? description : `${description.slice(0, 299).trimEnd()}…`;
    images.push({ id, url: url?.href ?? null, alt });
  }

  return images;
}
