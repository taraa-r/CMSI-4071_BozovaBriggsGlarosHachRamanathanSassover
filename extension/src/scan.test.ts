import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { ApiError, type AnalyzeRequest, type ItemResult } from "./api.ts";
import type { ImageCandidate } from "./imageDiscovery.ts";
import { MAX_IMAGES_PER_SCAN, MAX_ITEMS_PER_SCAN, scanPage, UNANALYZED_TEXT_EXPLANATION } from "./scan.ts";

const tab = { id: 1, url: "https://page.test/" };
const candidate = (name: string): ImageCandidate => ({ id: name, alt: name, url: new URL(name, tab.url).href });
const text = { id: "paragraph", text: "An eligible paragraph ".repeat(12), selector: "p" };
const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xdb, 0x42]);

function setup(
  context: TestContext,
  images: ImageCandidate[],
  makeResponse: typeof fetch,
  blocks = [text],
) {
  const originalChrome = Object.getOwnPropertyDescriptor(globalThis, "chrome");
  const injected: Array<{ func: { name: string }; args?: unknown[]; target: chrome.scripting.InjectionTarget }> = [];
  Object.assign(globalThis, {
    chrome: {
      scripting: {
        executeScript: async (options: (typeof injected)[number]) => {
          injected.push(options);
          // getMarkedElementOrder: the page has the images above the text.
          const pageOrder = [...images.map((image) => image.id), ...blocks.map((block) => block.id)];
          const results = { discoverImages: images, getMarkedElementOrder: pageOrder };
          const result = results[options.func.name as keyof typeof results] ?? blocks;
          return [{ documentId: "page-document", result }];
        },
      },
    },
  });
  context.after(() => {
    if (originalChrome) Object.defineProperty(globalThis, "chrome", originalChrome);
    else Reflect.deleteProperty(globalThis, "chrome");
  });
  const fetchMock = context.mock.method(globalThis, "fetch", makeResponse);
  return { injected, fetchMock };
}

function success(request: AnalyzeRequest) {
  const results: ItemResult[] = request.items.map((item) => ({
    item_id: item.item_id,
    type: item.type,
    overall_state: item.type === "text" ? "warning" : "unable_to_analyze",
    warning_evidence: item.type === "text" ? ["classifier"] : [],
    conflict: false,
    classifier: {
      status: item.type === "text" ? "completed" : "unsupported",
      estimate_kind: "model_estimate",
    },
    c2pa: { status: "missing_credential" },
    synthid: { status: "unavailable" },
    limitations: [],
    explanation: "Server explanation",
  }));
  return Response.json({ scan_id: request.scan_id, results, rule_version: "rule-1.0" });
}

test("text-only scan cannot discover or download images", async (context) => {
  const { injected, fetchMock } = setup(context, [candidate("photo.jpg")], async (_url, init) => {
    const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
    assert.deepEqual(request.items.map((item) => item.type), ["text"]);
    return success(request);
  });
  const outcome = await scanPage(tab, "screen", "text", new AbortController().signal);
  assert.equal(outcome.results.length, 1);
  assert.equal(outcome.images.size, 0);
  assert.equal(fetchMock.mock.callCount(), 1);
  assert.deepEqual(injected.map(({ func }) => func.name), ["extractVisibleTextBlocks", "getMarkedElementOrder"]);
});

test("image opt-in scans selected content, sends unchanged files and maps mixed results", async (context) => {
  const requests: AnalyzeRequest[] = [];
  const { injected } = setup(context, [candidate("photo.jpg"), candidate("mirror.jpg")], async (url, init) => {
    if (!String(url).endsWith("/analyze")) {
      assert.equal(init?.credentials, "omit");
      assert.equal(init?.referrerPolicy, "no-referrer");
      return new Response(jpeg, { headers: { "Content-Type": "application/octet-stream" } });
    }
    const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
    requests.push(request);
    return success(request);
  });

  const outcome = await scanPage(tab, "selected", "text_and_images", new AbortController().signal);
  assert.deepEqual(injected.map(({ func, args }) => [func.name, args]), [
    ["extractSelectedTextBlocks", undefined], ["discoverImages", ["selected", MAX_IMAGES_PER_SCAN + 1]],
    ["getMarkedElementOrder", undefined],
  ]);
  assert.deepEqual(injected[1].target, { tabId: tab.id, documentIds: ["page-document"] });
  assert.deepEqual(injected[2].target, { tabId: tab.id, documentIds: ["page-document"] });
  assert.deepEqual(outcome.pageOrder, ["photo.jpg", "mirror.jpg", "paragraph"]);
  assert.deepEqual(outcome.results.map((result) => result.type), ["text", "image"]);
  assert.equal(requests.length, 2);
  assert.equal(requests[0].scan_id, requests[1].scan_id);
  const item = requests[1].items[0];
  assert.equal(item.mime_type, "image/jpeg");
  assert.equal(item.source_url, undefined);
  assert.deepEqual(Buffer.from(item.image_base64!, "base64"), Buffer.from(jpeg));
  assert.equal(outcome.domMarkers.get(item.item_id), "photo.jpg");
  assert.equal(outcome.images.get(item.item_id)?.alt, "photo.jpg");
});

test("image failures leave later results available and unsupported files never upload", async (context) => {
  const imagePaths = ["cross-origin.jpg", "animation.webp", "spoofed.jpg", "oversized.png", "rejected.jpg", "ok.jpg"];
  let uploads = 0;
  setup(context, imagePaths.map(candidate), async (url, init) => {
    switch (new URL(String(url)).pathname) {
      case "/cross-origin.jpg":
        throw new TypeError("Failed to fetch");
      case "/animation.webp":
        return new Response(Uint8Array.from([...Buffer.from("RIFF....WEBPVP8X...."), 2]));
      case "/spoofed.jpg":
        return new Response("GIF89a", { headers: { "Content-Type": "image/jpeg" } });
      case "/oversized.png":
        return new Response(jpeg, { headers: { "Content-Length": String(10 * 1024 * 1024 + 1) } });
      case "/rejected.jpg":
        return new Response(jpeg);
      case "/ok.jpg":
        return new Response(Uint8Array.from([...jpeg, 1]));
      default: {
        const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
        if (request.items[0].type === "image" && ++uploads === 1) return new Response(null, { status: 500 });
        return success(request);
      }
    }
  });

  const outcome = await scanPage(tab, "screen", "text_and_images", new AbortController().signal);
  assert.equal(outcome.results.length, 2);
  assert.equal(uploads, 2);
  assert.equal(outcome.skipped.length, 5);
  assert.ok(outcome.skipped.every((item) => item.type === "image"));
  assert.match(outcome.skipped[0].explanation, /restrict access/);
  assert.match(outcome.skipped[1].explanation, /Animated WebP/);
  assert.match(outcome.skipped[2].explanation, /JPEG, PNG/);
  assert.match(outcome.skipped[3].explanation, /10 MiB/);
  assert.match(outcome.skipped[4].explanation, /server encountered an error/);
});

test("a cancelled scan never starts discovery or network requests", async (context) => {
  const { injected, fetchMock } = setup(context, [candidate("photo.jpg")], async () => new Response());
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(scanPage(tab, "screen", "text_and_images", controller.signal), { name: "AbortError" });
  assert.equal(injected.length, 0);
  assert.equal(fetchMock.mock.callCount(), 0);
});

test("cancelling at download aborts the request and prevents uploads or later downloads", async (context) => {
  const controller = new AbortController();
  const { fetchMock } = setup(context, [candidate("photo.jpg"), candidate("next.jpg")], async (_url, init) => {
    assert.equal(init?.signal?.aborted, false);
    controller.abort();
    assert.equal(init?.signal?.aborted, true);
    return new Response(jpeg);
  }, []);
  await assert.rejects(scanPage(tab, "screen", "text_and_images", controller.signal), { name: "AbortError" });
  assert.equal(fetchMock.mock.callCount(), 1);
});

test("cancelling during an image upload aborts it and prevents the next download", async (context) => {
  const controller = new AbortController();
  const { fetchMock } = setup(context, [candidate("photo.jpg"), candidate("next.jpg")], async (url, init) => {
    if (String(url).endsWith("/analyze")) {
      controller.abort();
      assert.equal(init?.signal?.aborted, true);
      return new Response(null, { status: 200 });
    }
    return new Response(jpeg);
  }, []);
  await assert.rejects(scanPage(tab, "screen", "text_and_images", controller.signal), { name: "AbortError" });
  assert.equal(fetchMock.mock.callCount(), 2);
});

test("a text API error preserves image results in the same scan", async (context) => {
  setup(context, [candidate("photo.jpg")], async (url, init) => {
    if (!String(url).endsWith("/analyze")) return new Response(jpeg);
    const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
    if (request.items[0].type === "text") {
      return Response.json({ error: { code: "internal_error" } }, { status: 500 });
    }
    return success(request);
  });
  const outcome = await scanPage(tab, "screen", "text_and_images", new AbortController().signal);
  assert.ok(outcome.textError);
  assert.equal(outcome.results[0].type, "image");
});

test("text the server can't analyze (e.g. not English) is unable to analyze, not a scan error", async (context) => {
  const blocks = Array.from({ length: 12 }, (_, index) => ({ ...text, id: `paragraph-${index}` }));
  const { fetchMock } = setup(context, [], async (_url, init) => {
    const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
    // The first batch of 10 is all French; the second batch is English.
    if (request.items.length === 10) {
      return Response.json({ error: { code: "no_analyzable_items" } }, { status: 400 });
    }
    return success(request);
  }, blocks);
  const outcome = await scanPage(tab, "screen", "text", new AbortController().signal);
  assert.equal(fetchMock.mock.callCount(), 2);
  assert.equal(outcome.textError, undefined);
  assert.equal(outcome.results.length, 12);
  const unanalyzed = outcome.results.slice(0, 10);
  assert.ok(unanalyzed.every((result) => result.overall_state === "unable_to_analyze"));
  assert.ok(unanalyzed.every((result) => result.explanation === UNANALYZED_TEXT_EXPLANATION));
  assert.deepEqual(outcome.results.slice(10).map((result) => result.overall_state), ["warning", "warning"]);
});

test("text-only scanning keeps 10-item batches and skips invalid-length text", async (context) => {
  const blocks = [
    ...Array.from({ length: 11 }, (_, index) => ({ ...text, id: `p${index}` })),
    { ...text, id: "short", text: "Short", skipped: true, skipExplanation: "Too short to analyze" },
  ];
  const requests: AnalyzeRequest[] = [];
  setup(context, [], async (_url, init) => {
    const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
    requests.push(request);
    return success(request);
  }, blocks);
  const outcome = await scanPage(tab, "screen", "text", new AbortController().signal);
  assert.deepEqual(requests.map((request) => request.items.length), [10, 1]);
  assert.equal(requests[0].scan_id, requests[1].scan_id);
  assert.equal(outcome.results.length, 11);
  assert.equal(outcome.skipped[0].domMarkerId, "short");
});

test("an oversized response without a Content-Length is stopped during download", async (context) => {
  let cancelled = false;
  const chunk = new Uint8Array(1024 * 1024);
  const { fetchMock } = setup(context, [candidate("large.png")], async () => {
    const body = new ReadableStream({
      pull: (stream) => stream.enqueue(chunk),
      cancel: () => {
        cancelled = true;
      },
    });
    return new Response(body);
  }, []);
  const outcome = await scanPage(tab, "screen", "text_and_images", new AbortController().signal);
  assert.equal(fetchMock.mock.callCount(), 1);
  assert.match(outcome.skipped[0].explanation, /10 MiB/);
  assert.equal(cancelled, true);
});

for (const [label, blocks] of [["with text", [text]], ["with only images", []]] as const) {
  test(`an unreachable server fails a scan with images ${label}, like a text-only scan`, async (context) => {
    setup(
      context,
      [candidate("photo.jpg")],
      async (url) => {
        if (String(url).endsWith("/analyze")) throw new TypeError("Failed to fetch");
        return new Response(jpeg);
      },
      [...blocks],
    );
    await assert.rejects(
      scanPage(tab, "screen", "text_and_images", new AbortController().signal),
      (error) => error instanceof ApiError && error.status === null,
    );
  });
}

test("a scan sends at most 100 text and image items, leaving later text out", async (context) => {
  const blocks = Array.from({ length: 105 }, (_, index) => ({ ...text, id: `paragraph-${index}` }));
  const shortBlock = { id: "short", text: "Too short.", selector: "p", skipped: true, skipExplanation: "Too short to analyze" };
  const sentText: string[] = [];
  setup(
    context,
    [candidate("photo.jpg")],
    async (url, init) => {
      if (!String(url).endsWith("/analyze")) return new Response(jpeg);
      const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
      sentText.push(...request.items.filter((item) => item.type === "text").map((item) => item.item_id));
      return success(request);
    },
    [...blocks, shortBlock],
  );
  const outcome = await scanPage(tab, "screen", "text_and_images", new AbortController().signal);
  // One image leaves room for 99 paragraphs; the other 6 aren't sent.
  assert.equal(sentText.length, MAX_ITEMS_PER_SCAN - 1);
  assert.equal(outcome.uncheckedCount, 6);
  assert.equal(outcome.results.length, MAX_ITEMS_PER_SCAN);
  // Skipped text doesn't count toward the limit and is still listed.
  assert.ok(outcome.skipped.some((item) => item.domMarkerId === "short"));
});

test("a scan checks the first 15 images and reports when the page had more", async (context) => {
  const uploads: string[] = [];
  // Each download differs by one trailing byte, so none is skipped as a duplicate image.
  let downloads = 0;
  const makeResponse = async (url: string | URL | Request, init?: RequestInit) => {
    if (!String(url).endsWith("/analyze")) return new Response(new Uint8Array([...jpeg, downloads++ % 256]));
    const request = JSON.parse(String(init?.body)) as AnalyzeRequest;
    uploads.push(...request.items.filter((item) => item.type === "image").map((item) => item.item_id));
    return success(request);
  };
  // Discovery is asked for one more than the limit; here it finds that many.
  const many = Array.from({ length: MAX_IMAGES_PER_SCAN + 1 }, (_, index) => candidate(`photo-${index}.jpg`));
  setup(context, many, makeResponse);
  const outcome = await scanPage(tab, "selected", "text_and_images", new AbortController().signal);
  assert.equal(uploads.length, MAX_IMAGES_PER_SCAN);
  assert.equal(outcome.imageLimitReached, true);

  // Exactly 15 images: all checked, no notice.
  uploads.length = 0;
  setup(context, many.slice(0, MAX_IMAGES_PER_SCAN), makeResponse);
  const exact = await scanPage(tab, "selected", "text_and_images", new AbortController().signal);
  assert.equal(uploads.length, MAX_IMAGES_PER_SCAN);
  assert.equal(exact.imageLimitReached, undefined);
});
