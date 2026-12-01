# Legacy: archived expression research

This directory preserves the emotion and accent research that is **not part of
the current VOIX scope**. The current scope is documented in
[`docs/SCOPE.md`](../docs/SCOPE.md): face-to-voice identity, candidate
generation, and the demo-only face-derived character sketch.

## Why this was archived

The four-accent control did not survive an evaluation-only diagnostic. On the
cached CommonAccent embeddings, the generated accent conditions collapsed to
voice identity: nearest-centroid accuracy was `0.250` (chance), the intended
accent centroid was not the nearest one (mean margin `-0.129`), and every accent
condition of a voice received the same classifier label. The report is
[`results/evaluation/accent_collapse_v1/FINDINGS.md`](results/evaluation/accent_collapse_v1/FINDINGS.md).
No audio was synthesized, selected, ranked, or filtered by that diagnostic.

The emotion panel was also at chance on the generated v3 clips, and no human
emotion/accent identification study exists. Neither track is a current
capability. The explicit accent/emotion model modules and pipeline parameters
remain in the main tree only as a dormant, no-default surface; they are not
advertised as current features.

## Layout

The archive keeps the original repository-relative layout:

```
legacy/
  scripts/audit/        expression audits
  scripts/data/         GLOBE/CREMA-D data preparation
  scripts/demo/         v1/v2/v3 expression demo generators
  scripts/evaluation/   expression gates, panels, diagnostics
  scripts/training/     expression residuals/classifiers/adapters
  tests/                tests for the archived scripts
  docs/                 archived scope, accent-study protocol
  results/              archived expression demos, panels, reports, logs
```

Because the layout is preserved, archived scripts and tests still resolve
`ROOT` to this `legacy/` directory. Relative paths inside the archived documents
are therefore rooted here, not at the repository root. The tests are not
collected by the default `pytest` run (`testpaths = ["tests"]`). To run them
explicitly:

```powershell
python -m pytest legacy/tests -q
```

Some archived tests or scripts expect local corpora under `legacy/data/` that
were not moved. Those failures are data-availability failures, not current-scope
regressions.

## What is not here

- The canonical CFVN/CVAE/StyleAdapter/StyleTTS2 path.
- The current character-demo launcher, calibration, and tests.
- The explicit accent/emotion model modules and pipeline parameters, which stay
  in `voix/` as a dormant surface with no default selection.
- Local raw corpora and ignored checkpoints. They remain where they were; do
  not commit them.

## Historical records

- [`docs/SCOPE_2026-10-28.md`](docs/SCOPE_2026-10-28.md): the prior scope that
  included emotion and accent.
- [`results/RESEARCH_STATUS_2026-11-28.md`](results/RESEARCH_STATUS_2026-11-28.md):
  the prior status index centred on the v3 expression demo.
- [`docs/ACCENT_STUDY.md`](docs/ACCENT_STUDY.md): a deferred, pre-registered
  human accent study protocol. It was not executed.
