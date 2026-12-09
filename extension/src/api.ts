// Types and client for the RealEye server. Must match docs/api-contract.md.

export const API_URL = "http://127.0.0.1:8000";

export type ItemType = "text" | "image";
export type OverallState = "warning" | "inconclusive" | "unable_to_analyze";

export interface AnalyzeItem {
  item_id: string;
  type: ItemType;
  text?: string;
  image_base64?: string;
  mime_type?: "image/jpeg" | "image/png" | "image/webp";
  source_url?: string;
}

export interface AnalyzeRequest {
  scan_id: string;
  page_url: string;
  scan_time: string;
  items: AnalyzeItem[];
}

/** The server's result for one item (see docs/api-contract.md for each field). */
export interface ItemResult {
  item_id: string;
  type: ItemType;
  overall_state: OverallState;
  conflict: boolean;
  warning_evidence: ("classifier" | "c2pa" | "synthid")[];
  classifier: {
    status: "completed" | "unsupported" | "error";
    estimate?: number | null;
    estimate_kind: "model_estimate";
    label?: "ai" | "human" | null;
    threshold?: number | null;
    model_version?: string | null;
    reason?: "length" | "language" | "size" | null;
    analyzed_chars?: number | null;
    total_chars?: number | null;
  };
  c2pa: { status: string; source_type?: string | null };
  synthid: { status: string };
  limitations: string[];
  explanation: string;
}

export interface AnalyzeResponse {
  scan_id: string;
  rule_version: string;
  results: ItemResult[];
}

/** A failed request. `status` is null when the server could not be reached. */
export class ApiError extends Error {
  readonly status: number | null;
  readonly code: string | null;

  constructor(status: number | null, code: string | null, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

// HTTP status codes the popup has its own message for.
const HTTP_PAYLOAD_TOO_LARGE = 413;
const HTTP_UNPROCESSABLE = 422;
const HTTP_TOO_MANY_REQUESTS = 429;
const HTTP_FIRST_SERVER_ERROR = 500;

const SERVICE_UNAVAILABLE_MESSAGE = "Service unavailable. Start the RealEye backend and try again.";
const INVALID_RESPONSE_MESSAGE = "The server returned an invalid response.";

/**
 * Turn an error from analyze() into a short message for the popup.
 *
 * @param error Whatever the scan threw.
 * @returns A sentence for the user.
 */
export function friendlyApiError(error: unknown): string {
  // A failed request: choose the message by status code, then by error code.
  if (error instanceof ApiError) {
    if (error.code === "model_unavailable") {
      return "The RealEye server's text model isn't loaded. Restart the server, and check that it can reach Hugging Face.";
    }
    switch (error.status) {
      case null:
        return SERVICE_UNAVAILABLE_MESSAGE;
      case HTTP_TOO_MANY_REQUESTS:
        return "Too many requests. Wait a moment and try again.";
      case HTTP_PAYLOAD_TOO_LARGE:
        return "The request was too large to analyze.";
      case HTTP_UNPROCESSABLE:
        return "The server could not accept this analysis request.";
      default:
        if (error.status >= HTTP_FIRST_SERVER_ERROR)
          return "The RealEye server encountered an error. Please try again.";
        if (error.code === "no_items") return "No eligible text was available to analyze.";
        return "The analysis request failed. Please try again.";
    }
  }

  // fetch throws a TypeError when the server can't be reached.
  if (error instanceof TypeError) {
    return SERVICE_UNAVAILABLE_MESSAGE;
  }

  return "The analysis could not be completed. Please try again.";
}

/**
 * POST one batch (up to 10 items) to /analyze.
 *
 * @param request The request body.
 * @returns The server's results.
 * @throws ApiError when the server can't be reached (status null), answers with an error status,
 *   or sends a body that isn't a valid response.
 */
export async function analyze(request: AnalyzeRequest, signal?: AbortSignal): Promise<AnalyzeResponse> {
  signal?.throwIfAborted();
  let response: Response;
  try {
    response = await fetch(`${API_URL}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal,
    });
  } catch {
    signal?.throwIfAborted();
    throw new ApiError(null, null, "Service unavailable");
  }

  const bodyText = await response.text().catch(() => "");
  signal?.throwIfAborted();

  // An error status: read the contract's error code and message, if the body has them.
  if (!response.ok) {
    let body: unknown = null;
    try {
      body = bodyText ? JSON.parse(bodyText) : null;
    } catch {
      body = null;
    }

    const record = body as { error?: { code?: string; message?: string }; detail?: unknown } | null;
    const code = record?.error?.code ?? null;
    const message = record?.error?.message;

    throw new ApiError(
      response.status,
      code,
      typeof message === "string" ? message : `Server returned ${response.status}`,
    );
  }

  let body: AnalyzeResponse;
  try {
    body = bodyText ? (JSON.parse(bodyText) as AnalyzeResponse) : (null as unknown as AnalyzeResponse);
  } catch {
    throw new ApiError(response.status, "invalid_response", INVALID_RESPONSE_MESSAGE);
  }

  // A 200 response must contain a results list.
  if (!body || !Array.isArray(body.results)) {
    throw new ApiError(response.status, "invalid_response", INVALID_RESPONSE_MESSAGE);
  }

  return body;
}
