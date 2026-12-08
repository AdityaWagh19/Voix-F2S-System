# VOIX Web

The public site for the VOIX face-to-voice research demo. Built with Next.js 16
(App Router), React 19, Tailwind CSS 4, and shadcn-style primitives on an
editorial cream, ink, and Electric Blue system.

![VOIX overview](../docs/screenshots/overview.png)

## Status

| Page | Route | State |
|---|---|---|
| Overview | `/` | Complete |
| Playground | `/playground` | Complete — live workbench through the BFF |
| Licenses | `/licenses` | Complete |

The Playground is intentionally not mocked. It calls the real asynchronous job
API through the same-origin BFF, validates uploads in the browser, requires
consent, polls job progress, and plays only the audio the API actually returns.
When the API is unavailable, the page shows an offline state instead of
simulated output.

## Release

The web surface is released as [`web-v0.1.0`](https://github.com/AdityaWagh19/Voix-F2S-System/releases/tag/web-v0.1.0).
See [`../docs/RELEASES.md`](../docs/RELEASES.md) for the tag policy and the
source bundle contents.

## Run locally

The site needs the API running and a server-side API key. The key is never
exposed to the browser.

```powershell
# terminal 1 — API from the repository root
python -m pip install -e ".[api,serving]"
$env:VOIX_API_KEY = "replace-with-a-long-random-key"
python -m voix serve --host 127.0.0.1 --port 8000

# terminal 2 — web
cd web
Copy-Item .env.example .env.local   # then set the same VOIX_API_KEY
npm ci
npm run dev
```

Open <http://localhost:3000>.

`.env.local` values:

```dotenv
VOIX_API_BASE_URL=http://127.0.0.1:8000
VOIX_API_KEY=<same key the API expects>
```

Never rename these to `NEXT_PUBLIC_*`.

## Scripts

```bash
npm run dev     # development server on port 3000
npm run build   # production build
npm start       # production server (required for the BFF)
npm run lint    # eslint
```

For the demo production server on port 3001:

```powershell
npm run build
npm start -- --port 3001
```

There is no static export: the Next.js Node server hosts
`/api/voix/[...path]`, which proxies only the six allowlisted API routes and
adds the bearer token server-side.

## BFF surface

| Method | Path | Upstream |
|---|---|---|
| `GET` | `/api/voix/health` | `/api/v1/health` |
| `GET` | `/api/voix/capabilities` | `/api/v1/capabilities` |
| `POST` | `/api/voix/jobs` | `/api/v1/jobs` |
| `GET` | `/api/voix/jobs/{id}` | `/api/v1/jobs/{id}` |
| `DELETE` | `/api/voix/jobs/{id}` | `/api/v1/jobs/{id}` |
| `GET` | `/api/voix/jobs/{id}/audio/{index}` | `/api/v1/jobs/{id}/audio/{index}` |

Audio responses forward `Range`, `Content-Type`, `Content-Disposition`,
`Accept-Ranges`, and `Content-Range`.

## Scope

Research and demo only. VOIX is not an identity match, not impersonation, and
not production-ready. Public or commercial use is blocked by the VoxCeleb2,
InsightFace, and StyleTTS2 terms and by face-consent requirements. See
[`../docs/SCOPE.md`](../docs/SCOPE.md) and the Licenses page.
