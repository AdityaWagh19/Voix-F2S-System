import type {
  ApiErrorBody,
  Capabilities,
  CreateJobInput,
  Health,
  Job,
  JobCreated,
} from "./types";

const BASE = "/api/voix";

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly requestId?: string;
  readonly retryAfter?: number;

  constructor(
    code: string,
    message: string,
    status: number,
    requestId?: string,
    retryAfter?: number,
  ) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.requestId = requestId;
    this.retryAfter = retryAfter;
  }
}

function parseRetryAfter(value: string | null) {
  if (!value) return undefined;

  const seconds = Number(value);
  if (Number.isFinite(seconds)) {
    return Math.max(1, Math.ceil(seconds));
  }

  const date = Date.parse(value);
  if (!Number.isNaN(date)) {
    return Math.max(1, Math.ceil((date - Date.now()) / 1000));
  }

  return undefined;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;

  try {
    response = await fetch(`${BASE}${path}`, {
      ...init,
      cache: "no-store",
    });
  } catch {
    throw new ApiError(
      "network_error",
      "The synthesis service is unreachable. Check that the API and frontend are running.",
      0,
    );
  }

  if (!response.ok) {
    let body: ApiErrorBody | null = null;
    try {
      body = (await response.json()) as ApiErrorBody;
    } catch {
      // The upstream may return a non-JSON proxy error.
    }

    throw new ApiError(
      body?.error?.code ?? "request_failed",
      body?.error?.message ?? `The request failed (${response.status}).`,
      response.status,
      body?.error?.request_id,
      parseRetryAfter(response.headers.get("retry-after")),
    );
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return (await response.json()) as T;
}

export function getHealth() {
  return request<Health>("/health");
}

export function getCapabilities() {
  return request<Capabilities>("/capabilities");
}

export function createJob(input: CreateJobInput) {
  const form = new FormData();
  form.append("face", input.face);
  form.append("text", input.text);
  form.append("num_voices", String(input.numVoices));
  form.append("temperature", String(input.temperature));
  form.append("selection", input.selection);
  if (input.seed != null) form.append("seed", String(input.seed));
  form.append("watermark", String(input.watermark));
  form.append("consent", "true");
  form.append("consent_version", input.consentVersion);

  return request<JobCreated>("/jobs", {
    method: "POST",
    body: form,
  });
}

export function getJob(jobId: string) {
  return request<Job>(`/jobs/${encodeURIComponent(jobId)}`);
}

export function deleteJob(jobId: string) {
  return request<void>(`/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}

export function audioUrl(jobId: string, index: number, download = false) {
  const suffix = download ? "?download=1" : "";
  return `${BASE}/jobs/${encodeURIComponent(jobId)}/audio/${index}${suffix}`;
}
