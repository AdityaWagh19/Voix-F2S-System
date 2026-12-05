# VOIX HTTP API

The API exposes the canonical face-to-voice path as a small asynchronous job
service.  It is designed for the Playground page and for controlled demos, not
for accounts, history, billing, or public anonymous traffic.

- **Local GPU by default**: the API runs beside `VoixService` on the operator's
  machine.
- **Same API on AWS**: package the same process in a GPU container and put it
  behind Nginx/Caddy.  The frontend does not change.
- **No visitor-side GPU**: the browser cannot run the PyTorch/StyleTTS2 stack.

The API layer lives in [`voix/api/`](../voix/api/) and adds no new model stages.

---

## 1. Run it

Install the API extra and set an API key of at least 16 characters:

```powershell
.venv\Scripts\Activate.ps1
pip install -e ".[api]"

$env:VOIX_API_KEY = "replace-with-a-long-random-key"
$env:VOIX_API_ALLOW_INSECURE = "0"   # default
python -m voix serve --host 127.0.0.1 --port 8000
```

Equivalent factory invocation:

```powershell
python -m uvicorn voix.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

OpenAPI is at `http://127.0.0.1:8000/docs` while
`VOIX_API_ENABLE_DOCS=true` (the default).  Disable it in production.

The first synthesis loads the neural pipeline and can take minutes on a small
GPU; later requests are faster.  The API returns a job immediately and the
client polls.

### End-to-end smoke test

```powershell
python scripts/demo/check_api.py `
  --base-url http://127.0.0.1:8000 `
  --api-key $env:VOIX_API_KEY `
  --image path\to\male.jpg `
  --image path\to\female.jpg `
  --num-voices 1 --temperature 0 --no-watermark
```

The script polls each job, downloads every candidate, verifies 24 kHz mono
16-bit PCM WAV, and deletes the jobs unless `--keep-jobs` is passed.

---

## 2. Endpoints

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| `GET` | `/api/v1/health` | No | Readiness, device, queue, and path-free checks |
| `GET` | `/api/v1/capabilities` | No | Limits, defaults, modes, watermark availability |
| `POST` | `/api/v1/jobs` | Yes | Upload a face, text, and settings; create a job |
| `GET` | `/api/v1/jobs/{job_id}` | Yes | Poll status, progress, result, or error |
| `GET` | `/api/v1/jobs/{job_id}/audio/{index}` | Yes | Stream one 24 kHz WAV candidate |
| `DELETE` | `/api/v1/jobs/{job_id}` | Yes | Cancel a queued/running job or delete a finished one |

There is no WebSocket, no account system, no database, and no endpoint that
returns a filesystem path.

### Health

`GET /api/v1/health` is public and model-free.  It checks the artifact manifest,
package/cache presence, device, and queue.  It does **not** load the neural
pipeline.

```json
{
  "status": "ready",
  "ready": true,
  "device": "cuda",
  "version": "0.1.0",
  "checks": {
    "artifacts": true,
    "tts_backend": true,
    "tts_cache": true,
    "watermarker": true,
    "watermark_cache": true
  },
  "warnings": [],
  "errors": [],
  "queue": {
    "queued": 0,
    "running": false,
    "capacity": 8,
    "worker_alive": true
  }
}
```

`status` is `ready`, `degraded` (warnings but usable), or `not_ready`.  Warning
and error values are stable codes such as `tts_cache_incomplete`,
`missing_artifact`, or `cuda_unavailable`; they never contain filesystem paths.
The Playground should keep **Generate** disabled unless `ready` is true.

### Capabilities

`GET /api/v1/capabilities` is public and returns the supported surface.  It
deliberately has no gender or age override fields.

```json
{
  "identity_path": "CFVN -> CVAE -> StyleAdapter -> StyleTTS2",
  "candidate_count": { "min": 1, "max": 10, "default": 3 },
  "temperature": { "min": 0.0, "max": 3.0, "default": 1.0 },
  "selection": ["independent", "diverse"],
  "watermark": {
    "available": true,
    "cached": true,
    "default": true,
    "required": false
  },
  "text": { "max_chars": 600 },
  "upload": {
    "max_mb": 8.0,
    "formats": ["image/jpeg", "image/png", "image/webp"],
    "min_dimension": 256,
    "max_dimension": 4096
  },
  "audio": { "format": "wav", "sample_rate": 24000 },
  "modes": {
    "stable": { "temperature": 0.0, "num_voices": 1, "selection": "independent" },
    "explore": { "temperature": 1.0, "num_voices": 3, "selection": "diverse" }
  },
  "consent": { "required": true, "version": "2026-12-03" }
}
```

If AudioSeal is not installed, `watermark.available` and `watermark.default`
are false.  An explicit watermark request then returns `503
watermark_unavailable`; the API does not silently return unwatermarked audio
while claiming success.

### Create a job

`POST /api/v1/jobs` uses `multipart/form-data`.

| Field | Type | Required | Notes |
|---|---|---:|---|
| `face` | file | Yes | JPEG, PNG, or WebP, one still image, 8 MB max |
| `text` | string | Yes | 1–600 characters |
| `num_voices` | int | No | 1–10; default from `/capabilities` (3) |
| `temperature` | float | No | 0–3; default from `/capabilities` (1.0); 0 requires one candidate |
| `selection` | string | No | `independent` or `diverse`; default from `/capabilities` (`diverse`) |
| `seed` | int | No | 0–2³¹−1 for repeatability |
| `watermark` | bool | No | Deployment default; usually true |
| `consent` | bool | Yes | Must be true |
| `consent_version` | string | No | Version of the consent text shown |

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/jobs `
  -H "Authorization: Bearer $env:VOIX_API_KEY" `
  -F "face=@face.jpg;type=image/jpeg" `
  -F "text=Hello from VOIX." `
  -F "num_voices=3" `
  -F "temperature=1.0" `
  -F "selection=diverse" `
  -F "watermark=true" `
  -F "consent=true"
```

Response `202 Accepted`:

```json
{
  "job_id": "8f2c9d0a4b6e4f3a9c1d2e3f4a5b6c7d",
  "status": "queued",
  "created_at": "2026-12-03T12:00:00Z",
  "poll_url": "/api/v1/jobs/8f2c9d0a4b6e4f3a9c1d2e3f4a5b6c7d"
}
```

Omitted `num_voices`, `temperature`, and `selection` use the deployment
defaults returned by `/api/v1/capabilities`.

Validation before queuing:

- consent must be true;
- text length and NUL characters;
- candidate count, temperature, selection, and seed;
- multipart MIME type, file signature, decoded image, dimensions, animation;
- file size;
- service readiness;
- watermark availability and policy;
- queue capacity.

Face detection itself happens inside the worker because it loads the face
models.  An image with no detectable face fails later with
`face_not_detected`.

Uploads are re-encoded to a clean JPEG.  EXIF and other metadata are removed,
transparency is flattened, animated inputs are rejected, and the longest side is
bounded by `VOIX_API_MAX_OUTPUT_DIMENSION` (default 2048).

### Poll a job

`GET /api/v1/jobs/{job_id}`:

```json
{
  "job_id": "8f2c9d0a4b6e4f3a9c1d2e3f4a5b6c7d",
  "status": "running",
  "created_at": "2026-12-03T12:00:00Z",
  "started_at": "2026-12-03T12:00:01Z",
  "finished_at": null,
  "progress": {
    "stage": "synthesis",
    "message": "Synthesizing candidate 2/3...",
    "current": 2,
    "total": 3
  },
  "request": {
    "num_voices": 3,
    "temperature": 1.0,
    "selection": "diverse",
    "seed": null,
    "watermark": true,
    "text_length": 16,
    "consent_version": "2026-12-03"
  },
  "result": null,
  "error": null
}
```

Statuses: `queued`, `running`, `succeeded`, `failed`.

Success:

```json
{
  "status": "succeeded",
  "result": {
    "latency_seconds": 12.4,
    "execution_device": "cuda",
    "fallback": null,
    "warnings": [],
    "candidates": [
      {
        "index": 1,
        "duration_seconds": 3.2,
        "sample_rate": 24000,
        "audio_url": "/api/v1/jobs/8f2c.../audio/1",
        "download_url": "/api/v1/jobs/8f2c.../audio/1?download=1",
        "is_watermarked": true,
        "watermark_status": "embedded",
        "backend": "neural",
        "f0_mean_hz": 182.4,
        "rms_energy": 0.08,
        "peak_amplitude": 0.9
      }
    ]
  },
  "error": null
}
```

`fallback` is `null` or `cuda_oom_cpu`.  `warnings` may contain
`cpu_fallback` or `formant_fallback`; a frontend must not label formant-fallback
audio as a neural voice demo.

Failure:

```json
{
  "status": "failed",
  "result": null,
  "error": {
    "code": "face_not_detected",
    "message": "No face was detected in the uploaded image."
  }
}
```

### Audio

`GET /api/v1/jobs/{job_id}/audio/{index}` returns one candidate, with `index`
starting at 1.

- `Content-Type: audio/wav`
- `Content-Disposition: inline; filename="voix_candidate_1.wav"`
- `Cache-Control: no-store`
- `?download=1` switches to `attachment`
- requires the API key

A same-origin BFF can proxy the WAV with the bearer token and return a URL that
a plain `<audio>` element or download link can use without credentials in the
browser; the web app in [`web/`](../web/) does this.  If the browser calls the
API directly instead, fetch the WAV with the authorization header and create a
blob URL.  A bare `<audio src="...">` cannot attach a bearer token across
origins.  Never build a filesystem path from `index`; the server looks up the
job's stored candidate path.

### Delete

`DELETE /api/v1/jobs/{job_id}` returns `204 No Content`.

- **Queued**: removed immediately; the worker skips it.
- **Running**: cancel requested; the current TTS pass is not interrupted, but its
  result is discarded and the job directory is deleted.
- **Finished**: audio and metadata are deleted.

Jobs also expire after `VOIX_API_JOB_TTL_SECONDS` (default 3600).  Expired or
deleted jobs return `404 job_not_found`.

---

## 3. Security model

| Area | Implementation |
|---|---|
| Auth | `Authorization: Bearer <key>`; constant-time compare; `X-API-Key` also accepted |
| Key policy | `VOIX_API_KEY` required, minimum 16 characters; server refuses to start otherwise |
| Transport | HTTPS at the reverse proxy; optional HSTS via `VOIX_API_ENABLE_HSTS=1` |
| CORS | Same-origin by default; exact origins only via `VOIX_API_CORS_ORIGINS`; wildcard rejected |
| Rate limit | In-memory sliding window per key + client IP (default 10/minute) |
| Queue | One worker; `VOIX_API_MAX_ACTIVE_JOBS` default 8; `503 queue_full` when saturated |
| Upload | MIME + magic + decode checks, 8 MB max, 256–4096 px, animation rejected, metadata stripped |
| Privacy | Face upload deleted after the synthesis attempt; text is not returned or logged; jobs expire |
| Consent | `consent=true` required; only the consent version is stored |
| Errors | Stable codes, generic messages, request id; stack traces stay server-side |
| Headers | `nosniff`, `DENY`, `no-referrer`, permissions policy, `no-store` on API responses |
| Docs | Enabled by default for development; set `VOIX_API_ENABLE_DOCS=false` in production |

The API key must stay on the server.  For a public website, use a same-origin
frontend server/BFF that holds the key and proxies only the six endpoints.
Never put the key in browser JavaScript.  If the frontend is on a different
origin, list that exact origin in `VOIX_API_CORS_ORIGINS`, but a same-origin BFF
is simpler and safer.

### Error codes

`invalid_request`, `consent_required`, `unsupported_media_type`,
`payload_too_large`, `invalid_image`, `image_too_small`, `image_too_large`,
`unauthorized`, `rate_limited`, `queue_full`, `service_not_ready`,
`watermark_unavailable`, `watermark_required`, `job_not_found`,
`job_not_ready`, `audio_not_found`, `face_not_detected`, `out_of_memory`,
`backend_unavailable`, `synthesis_failed`, `internal_error`, `not_found`,
`method_not_allowed`.

Error envelope:

```json
{
  "error": {
    "code": "rate_limited",
    "message": "Too many job requests. Try again shortly.",
    "request_id": "..."
  }
}
```

---

## 4. Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VOIX_API_KEY` | none | Required bearer key, at least 16 chars |
| `VOIX_API_ALLOW_INSECURE` | `0` | Development escape hatch; never use publicly |
| `VOIX_API_DEVICE` | `VOIX_DEVICE` or auto | `cuda`, `cpu`, or `mps` |
| `VOIX_API_DATA_DIR` | `.cache/api/jobs` | Job directory root |
| `VOIX_API_MAX_UPLOAD_MB` | `8` | Upload limit |
| `VOIX_API_MAX_TEXT_CHARS` | `600` | Text limit |
| `VOIX_API_MIN_IMAGE_DIMENSION` | `256` | Minimum width/height |
| `VOIX_API_MAX_IMAGE_DIMENSION` | `4096` | Maximum width/height |
| `VOIX_API_MAX_OUTPUT_DIMENSION` | `2048` | Downscale longest side |
| `VOIX_API_RATE_LIMIT_REQUESTS` | `10` | Job creations per window |
| `VOIX_API_RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate-limit window |
| `VOIX_API_MAX_ACTIVE_JOBS` | `8` | Queued + running cap |
| `VOIX_API_JOB_TTL_SECONDS` | `3600` | Finished/queued job lifetime |
| `VOIX_API_JANITOR_INTERVAL_SECONDS` | `30` | Cleanup interval |
| `VOIX_API_DEFAULT_CANDIDATES` | `3` | Default when `num_voices` is omitted |
| `VOIX_API_DEFAULT_TEMPERATURE` | `1.0` | Default when `temperature` is omitted |
| `VOIX_API_DEFAULT_SELECTION` | `diverse` | Default when `selection` is omitted |
| `VOIX_API_WATERMARK_DEFAULT` | `1` | Default watermark policy when AudioSeal is available |
| `VOIX_API_WATERMARK_REQUIRED` | `0` | Reject unwatermarked jobs |
| `VOIX_API_CONSENT_VERSION` | `2026-12-03` | Stored consent version |
| `VOIX_API_CORS_ORIGINS` | empty | Comma-separated exact origins |
| `VOIX_API_ENABLE_DOCS` | `1` | Enable `/docs` and `/openapi.json` |
| `VOIX_API_ENABLE_HSTS` | `0` | Add HSTS when TLS terminates upstream |
| `VOIX_API_TRUST_PROXY_HEADERS` | `0` | Trust `X-Forwarded-For` for rate-limit keys |

`VOIX_API_WATERMARK_REQUIRED=1` also requires
`VOIX_API_WATERMARK_DEFAULT=1`.

---

## 5. Deployment notes

### Local GPU

This is the recommended first deployment.  Run the API on the operator's
machine, bind to `127.0.0.1`, and keep the API key in the frontend server's
environment.  The browser talks to the same origin through the frontend server.

### AWS GPU

One GPU instance is enough for the first public demo.  `g4dn.xlarge` (T4,
16 GB) or `g5.xlarge` (A10G, 24 GB) avoids the local 4.29 GB constraint.
Do not use Lambda; it has no GPU.  Do not autoscale the in-memory queue.

```text
Browser
  -> Caddy/Nginx on EC2 (443)
      -> static frontend
      -> /api/v1/* reverse proxy
          -> FastAPI + Uvicorn, one worker
              -> VoixService -> GPU
```

Bake or mount the artifacts; do not download hundreds of MB on every cold
start.  Put the API key in the server environment, allow only 443 in the
security group, add WAF/rate limiting at the proxy if the demo is public, and
stop the instance when it is idle.  Set the proxy's request-body limit to about
9 MB as a second layer; the API validates uploads, but a proxy cap also covers
chunked bodies without a trustworthy `Content-Length`.  Licensing and consent
do not change in the cloud: VoxCeleb2/InsightFace/StyleTTS2 terms still apply.

The same container works locally and on AWS.  The job store is intentionally
in-memory, so run exactly one API process and one synthesis worker.

---

## 6. Contract tests

```powershell
python -m pytest tests/test_api.py -q
```

The suite uses a fake synthesis service and covers authentication, consent,
upload spoofing, size/dimension limits, malformed and animated images, rate
limiting, queue saturation, watermark policy, progress, success/failure status,
audio streaming, download disposition, cancellation, TTL expiry, CORS, docs
toggling, settings validation, and path-free errors.  It never loads a
checkpoint or touches the GPU.

For the real neural path, use the smoke script against a running server and
new, non-training face images.  That is the final check before frontend work.
The 2026-12-03 CUDA run on two fresh internet portraits is recorded in
[`results/api/live_smoke_2026-12-03.json`](../results/api/live_smoke_2026-12-03.json);
it includes both job IDs, WAV hashes and acoustic proxies, the 401/404 checks,
and the zero-retained-files cleanup check.
