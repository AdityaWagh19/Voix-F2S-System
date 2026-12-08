# Releases

VOIX ships two surfaces from one codebase:

| Surface | Tag prefix | Artifact |
|---|---|---|
| CLI and Python API | `cli-v*` | wheel, sdist, checksums |
| Web demo | `web-v*` | source bundle, checksums |

Tags are release labels, not forks. The CLI and web app share the same model
stack, service layer, and research constraints. Do not create long-lived `cli`
or `web` branches.

## Versioning

The shared core version lives in two places:

- `pyproject.toml` `[project].version`
- `web/package.json` `version`

Keep them equal when the core changes. A tag prefix identifies the surface; the
numeric version identifies the core. Both tags may point at the same commit when
both surfaces are ready.

Examples:

- Core and both surfaces change: tag `cli-v0.1.1` and `web-v0.1.1` at the same
  commit.
- CLI-only fix: tag `cli-v0.1.2` at the new commit. Leave the web tag where it
  is.
- Web-only fix: tag `web-v0.1.2` at the new commit. Leave the CLI tag where it
  is.

When the tags diverge, state the shared core commit in both release notes.

## What each release contains

### CLI

- `voix_f2s-<version>-py3-none-any.whl`
- `voix_f2s-<version>.tar.gz`
- `SHA256SUMS`

The wheel contains the `voix` Python package only. It does not contain `web/`,
model weights, model caches, or dataset-derived features. Users still need the
repository's `configs/artifacts.yaml` and setup scripts to restore artifacts.

### Web

- `voix-web-<version>-source.tar.gz`
- `SHA256SUMS`

The web bundle contains `web/`, the API and setup docs, the release policy, and
the README. It does not contain the Python API or model weights. The live demo
needs the API from the repository or the CLI release.

## Release checklist

1. Update `CHANGELOG.md`.
2. Update `pyproject.toml` and `web/package.json` if the core version changed.
3. Build and inspect the Python package:

   ```powershell
   python -m build
   python -m twine check dist/*
   ```

4. Verify the web build:

   ```powershell
   cd web
   npm ci
   npm run lint
   npm run build
   ```

5. Write `docs/releases/<tag>.md` from
   [`docs/releases/TEMPLATE.md`](releases/TEMPLATE.md).
6. Commit and push `main`.
7. Create annotated tags and push them:

   ```powershell
   git tag -a cli-v0.1.0 -m "VOIX CLI 0.1.0"
   git tag -a web-v0.1.0 -m "VOIX Web 0.1.0"
   git push origin cli-v0.1.0 web-v0.1.0
   ```

8. Watch the `Release CLI` and `Release Web` workflows. Each workflow builds the
   surface, writes checksums, and publishes a GitHub Release from the matching
   notes file.

The CLI workflow is `.github/workflows/release-cli.yml`. The web workflow is
`.github/workflows/release-web.yml`.

## GitHub presentation

GitHub shows one release as "Latest". The web release is marked latest for
visibility; the CLI release is not. Link both from the README and the web
runbook.

The tag's auto-generated source archive contains the whole repository, including
`web/`. That is expected. Point CLI users at the wheel or sdist, not the source
archive, when they need a web-free download.

## Licensing

Both releases are research and demo only. VOIX is not identity verification and
not impersonation. The MIT code license does not relicense the model weights or
dataset-derived features. VoxCeleb2, InsightFace, and StyleTTS2 terms and
face-consent requirements still block public or commercial use. Repeat this in
every release note.
