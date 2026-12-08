# VOIX Web 0.1.1

The interactive Next.js surface for VOIX: an overview, a four-step playground,
and a plain-language licenses page. This patch release keeps the web UI
unchanged and picks up the shared core audio-quality fixes.

## Highlights

- **Cleaner playground audio.** The API now applies the gender-matched
  style-manifold calibration and p95 norm guard in serving, removing the
  audible 8-12 kHz hiss and the occasional unstable multi-second output.
- **Correct export loudness.** Downloaded candidate WAVs preserve the -23 LUFS
  target instead of being peak-normalized to 0.90.
- **Female voice reliability.** Face uploads now map through explicit
  gender-matched calibration. Four female faces with web-default settings
  produced 12/12 candidates at 169-207 Hz median F0.
- **Packaged calibration.** The API wheel and this source bundle ship the same
  calibration artifact; the playground needs no research-output directory.

## Screenshots

<img src="https://raw.githubusercontent.com/AdityaWagh19/Voix-F2S-System/web-v0.1.1/docs/screenshots/overview.png" width="720" alt="VOIX overview page">

<img src="https://raw.githubusercontent.com/AdityaWagh19/Voix-F2S-System/web-v0.1.1/docs/screenshots/playground.png" width="720" alt="VOIX playground, face step">

## Run

Prerequisites: Python 3.10 to 3.12, the serving and API extras from the
`cli-v0.1.1` release, the model artifacts, and Node 22.

```powershell
# terminal 1, repository root
python -m pip install -e ".[api,serving]"
$env:VOIX_API_KEY = "replace-with-a-long-random-key"
python -m voix serve --host 127.0.0.1 --port 8000
```

```powershell
# terminal 2, web/
cd web
Copy-Item .env.example .env.local
# set VOIX_API_KEY to the same value used by the API
npm ci
npm run build
npm start -- --port 3001
```

Open <http://localhost:3001>. For development, `npm run dev` serves on port
3000.

The BFF needs the Next.js Node server. There is no static export.

## Artifacts

Download `voix-web-0.1.1-source.tar.gz` from the assets below. It contains
`web/`, the API and setup docs, the release policy, screenshots, and the
repository README. It does not contain the Python API, model weights, or model
caches. Use the `cli-v0.1.1` release or the repository for those.

Verify the checksum with `SHA256SUMS`.

## Compatibility

- Node 22 and npm 10.
- The API must expose `/api/v1/health`, `/api/v1/capabilities`, and the job
  endpoints documented in `docs/API.md`.
- The API key must match on both servers and must never use a `NEXT_PUBLIC_`
  prefix.
- Vercel Functions cap request bodies at about 4.5 MB. The API accepts 8 MB.
  Compress uploads if the BFF runs on Vercel; self-hosting has no such cap.

## Licensing

Research and demo only. VOIX is not identity verification and not
impersonation. Generated audio is a new synthetic voice, not a recording of the
person in the photo. Public or commercial use is blocked by the VoxCeleb2,
InsightFace, and StyleTTS2 terms and by face-consent requirements. See
`docs/SCOPE.md` and the Licenses page.
