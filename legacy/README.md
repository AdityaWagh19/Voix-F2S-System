# Legacy archive

This directory preserves material that is **not part of the current VOIX
scope**. It exists so retired experiments and their evidence remain inspectable
without being imported, tested, packaged, or advertised by the active project.
The current scope is [`docs/SCOPE.md`](../docs/SCOPE.md): face→voice identity,
candidate generation, the demo-only face-derived character sketch, and
evaluation-only proxies and gates.

Nothing here is maintained. Do not treat an archived result as a current
capability, and do not import an archived module from active code.

## What was archived

The archive keeps the original repository-relative layout so paths inside old
reports still make sense.

| Path | Contents |
|---|---|
| `voix/` | Retired `voix` modules: accent/emotion controls and adapters, expression metrics, LoRA training, Phase 3/identity tooling, naturalness and research-report helpers, non-serving data loaders, and the pets asset set |
| `scripts/` | Retired data preparation, training, evaluation, audit, demo, and maintenance scripts, including the v1/v2/v3 expression demos and the style-geometry generator |
| `tests/` | Tests for the archived modules and scripts, including expression, identity-ceiling, Phase 3, and structure-comparison suites |
| `docs/` | Historical research record, earlier scope, accent study protocol, identity and adapter audits, and Phase 3 pre-registration |
| `results/` | Archived accent, emotion, expression-demo, panel, audit, benchmark, training, checkpoint-history, LoRA, naturalness, and evaluation outputs |
| `configs/` | Retired research configuration |
| `checkpoints/` | Ignored experiment checkpoints and checkpoint history; not part of the canonical artifact manifest |
| `data/` | Ignored raw and processed corpora plus intermediates used by the archived research; not part of the current checkout contract |
| `constraints/` | Historical dependency constraints kept with the archive |
| `Initial Docs/` | Early literature survey and planning material |

## Why it was archived

- **Accent:** the evaluation-only CommonAccent diagnostic found that generated
  accent conditions collapsed to voice identity: nearest-centroid accuracy was
  `0.250` (chance), the intended centroid was not nearest (mean margin
  `-0.129`), and every accent condition of a voice received the same label.
  No audio was synthesized, selected, ranked, or filtered by that diagnostic.
  Accent is retired from the current scope.
- **Emotion:** the external panel was at chance on generated clips, and no
  human emotion-identification study exists. Emotion is retired from the
  current scope.
- **Identity and Phase 3 research:** the encoder-ceiling screen was a NO-GO and
  the face-specific identity experiments did not clear their gates. They are
  preserved as negative evidence, not as serving components.
- **Other research:** LoRA, style-geometry, naturalness, and prompt-audit work
  does not serve the canonical path or the current demo.
- **Historical records:** [`docs/MASTER.md`](docs/MASTER.md) is the consolidated
  historical ledger; [`docs/SCOPE_2026-10-28.md`](docs/SCOPE_2026-10-28.md) and
  [`results/RESEARCH_STATUS_2026-11-28.md`](results/RESEARCH_STATUS_2026-11-28.md)
  are the prior scope and status index.

## Running archived tests

Archived tests are not collected by the default `pytest` run
(`testpaths = ["tests"]`). They are preserved for reference only. Many import
modules that now live under `legacy/voix/` rather than the active `voix/`
package, and some require local corpora or ignored checkpoints that stay on
disk outside version control. Expect import or data-availability failures;
they are not current-scope regressions.

## What is not here

- The canonical CFVN/CVAE/StyleAdapter/StyleTTS2 serving path.
- The current character-demo launcher, calibration, or tests.
- The canonical artifact manifest or canonical checkpoints.
- Any claim that an archived experiment is a supported capability.
