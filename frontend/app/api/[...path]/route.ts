import type { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const OVERRIDE_KEY_HEADER = "x-finsight-key-override";

function config(): { baseUrl: string; apiKey: string } | null {
  const baseUrl = process.env.FINSIGHT_BASE_URL;
  const apiKey = process.env.FINSIGHT_API_KEY;
  if (!baseUrl || !apiKey) return null;
  return { baseUrl: baseUrl.replace(/\/+$/, ""), apiKey };
}

function upstreamHeaders(req: NextRequest): Headers {
  const cfg = config();
  const headers = new Headers();
  headers.set("accept", req.headers.get("accept") ?? "*/*");
  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  // Dev-only in-memory override from React state; env key otherwise.
  const override = req.headers.get(OVERRIDE_KEY_HEADER);
  headers.set("x-api-key", override && override.trim() ? override.trim() : (cfg?.apiKey ?? ""));
  return headers;
}

function responseHeaders(upstream: Response): Headers {
  const headers = new Headers();
  for (const name of ["content-type", "retry-after", "cache-control"]) {
    const value = upstream.headers.get(name);
    if (value) headers.set(name, value);
  }
  headers.set("x-accel-buffering", "no");
  return headers;
}

async function proxy(req: NextRequest): Promise<Response> {
  const cfg = config();
  if (!cfg) {
    return Response.json(
      { detail: "proxy misconfigured: set FINSIGHT_BASE_URL and FINSIGHT_API_KEY server-side" },
      { status: 502 },
    );
  }

  const { pathname, search } = req.nextUrl;
  const path = pathname.replace(/^\/api\/?/, "");
  const target = `${cfg.baseUrl}/${path}${search}`;

  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: req.method,
      headers: upstreamHeaders(req),
      body: req.method === "GET" || req.method === "HEAD" ? undefined : await req.arrayBuffer(),
      // Let the fetch dispatch avoid double-reading the body for SSE upstreams.
      cache: "no-store",
    });
  } catch {
    return Response.json({ detail: "backend unreachable" }, { status: 502 });
  }

  // Pass the (possibly streaming) body straight through; text/event-stream
  // must not be buffered so tokens arrive token-by-token.
  return new Response(upstream.body, {
    status: upstream.status,
    headers: responseHeaders(upstream),
  });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
