import type { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const API_BASE = (
  process.env.VOIX_API_BASE_URL ?? "http://127.0.0.1:8000"
).replace(/\/+$/, "");
const API_KEY = process.env.VOIX_API_KEY;

const SAFE_SEGMENT = /^[A-Za-z0-9_-]{1,128}$/;

// The API accepts an 8 MB image. Leave room for the multipart envelope and the
// short text field, but stop oversized bodies before they reach the upstream.
const MAX_JOB_BODY_BYTES = 9 * 1024 * 1024;

type RouteContext = {
  params: Promise<{ path: string[] }>;
};

type AllowedMethod = "GET" | "POST" | "DELETE";

function allowedMethods(path: string[]): AllowedMethod[] | null {
  if (path.length === 1 && path[0] === "health") return ["GET"];
  if (path.length === 1 && path[0] === "capabilities") return ["GET"];
  if (path.length === 1 && path[0] === "jobs") return ["POST"];
  if (path.length === 2 && path[0] === "jobs") return ["GET", "DELETE"];
  if (path.length === 4 && path[0] === "jobs" && path[2] === "audio") {
    return ["GET"];
  }
  return null;
}

function jsonError(
  status: number,
  code: string,
  message: string,
  extraHeaders?: HeadersInit,
) {
  return Response.json(
    { error: { code, message } },
    {
      status,
      headers: {
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        ...extraHeaders,
      },
    },
  );
}

async function proxy(request: NextRequest, context: RouteContext) {
  if (!API_KEY) {
    return jsonError(
      500,
      "server_misconfigured",
      "The frontend is missing the server-side VOIX_API_KEY.",
    );
  }

  const { path } = await context.params;

  if (!path?.length || !path.every((segment) => SAFE_SEGMENT.test(segment))) {
    return jsonError(400, "invalid_path", "Invalid API path.");
  }

  const methods = allowedMethods(path);
  if (!methods) {
    return jsonError(404, "not_found", "Not found.");
  }

  if (!methods.includes(request.method as AllowedMethod)) {
    return jsonError(405, "method_not_allowed", "Method not allowed.", {
      Allow: methods.join(", "),
    });
  }

  if (request.method === "POST") {
    const length = Number(request.headers.get("content-length") ?? "0");
    if (Number.isFinite(length) && length > MAX_JOB_BODY_BYTES) {
      return jsonError(
        413,
        "payload_too_large",
        "The upload is larger than this demo accepts.",
      );
    }
  }

  const target = `${API_BASE}/api/v1/${path.join("/")}${request.nextUrl.search}`;

  const headers = new Headers();
  headers.set("Authorization", `Bearer ${API_KEY}`);
  headers.set("Accept", request.headers.get("accept") ?? "application/json");

  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("Content-Type", contentType);

  const range = request.headers.get("range");
  if (range) headers.set("Range", range);

  const init: RequestInit & { duplex?: "half" } = {
    method: request.method,
    headers,
    cache: "no-store",
    signal: request.signal,
  };

  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = request.body;
    init.duplex = "half";
  }

  let upstream: Response;

  try {
    upstream = await fetch(target, init);
  } catch {
    return jsonError(
      502,
      "api_unreachable",
      "The synthesis service is unreachable. Check that the API is running.",
    );
  }

  const responseHeaders = new Headers();
  const upstreamType = upstream.headers.get("content-type") ?? "";

  for (const name of [
    "content-type",
    "content-disposition",
    "accept-ranges",
    "content-range",
    "cache-control",
    "retry-after",
    "x-request-id",
  ]) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }

  // Only trust the upstream length for a non-transformed audio stream.
  if (upstreamType.startsWith("audio/")) {
    const length = upstream.headers.get("content-length");
    if (length) responseHeaders.set("Content-Length", length);
  }

  if (!responseHeaders.has("cache-control")) {
    responseHeaders.set("Cache-Control", "no-store");
  }

  responseHeaders.set("X-Content-Type-Options", "nosniff");

  return new Response(upstream.body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: responseHeaders,
  });
}

export const GET = proxy;
export const POST = proxy;
export const DELETE = proxy;
