# EqGNN Compiler v0.1.0-alpha

## Summary

Alpha research-software release of **EqGNN Compiler**.

EqGNN Compiler v0.1.0-alpha is an alpha research-software prototype for compiling finite-game payoff/equilibrium structure into auditable, sheaf-structured, simplex-preserving GNN update rules. This release is intended for testing, feedback, and reproducibility review. It does not prove that GNNs are Nash solvers.

DOI: `10.5281/zenodo.20077010` (user-supplied; resolution status documented in `doi_audit.json`).

## Claim boundary

This project does not prove that GNNs solve Nash equilibria. It implements a traceable research-software prototype for compiling finite-game payoff/equilibrium structure into sheaf-structured, simplex-preserving GNN update rules and auditing the resulting dynamics with equilibrium-relevant metrics.

EqGNN Compiler is alpha research software. Results should be treated as experimental and independently verified.

## What is included

| File | Purpose |
|---|---|
| `eqgnn_compiler.py` | Main compiler module |
| `eml_oracle.py` | Optional EML compiler bridge module (enabled via `ENABLE_EML_ORACLE=1`) |
| `independent_five_pass_audit_v1.py` | First-principles regression v1 (38 checks) |
| `independent_five_pass_audit_v2.py` | First-principles regression v2 (39 checks) |
| `tests/test_eqgnn_compiler.py` | Pytest entry point |
| `examples/run_canonical_demo.py` | Prisoner's Dilemma canonical demo |
| `examples/README.md` | Examples documentation |
| `examples/outputs/canonical_demo_outputs/` | Pre-generated demo artifacts (5 files) |
| `README.md` | Project README |
| `MATHEMATICAL_ARCHITECTURE.md` | Formal mathematical architecture |
| `requirements.txt` | Runtime dependencies (numpy only) |
| `LICENSE` | MIT License |
| `CITATION.cff` | Citation metadata |
| `.zenodo.json` | Zenodo metadata |
| `audit_report.md` | Primary audit report |
| `mathematical_soundness_audit.md` | 5+5 pass mathematical audit |
| `reference_audit.json` | Every citation verified |
| `doi_audit.json` | DOI verification (user-supplied unverified) |
| `provenance_audit.md` | Provenance categorization |
| `hallucination_prevention_audit.md` | Hallucination-prevention audit |
| `audit_manifest.json` | Internal 16-pass audit manifest |
| `independent_audit_v1_manifest.json` | v1 regression manifest |
| `independent_audit_v2_manifest.json` | v2 regression manifest |
| `release_manifest.json` | Release manifest |
| `RELEASE_AUDIT_v0.1.0-alpha.md` | Release-audit summary |
| `RELEASE_NOTES_v0.1.0-alpha.md` | This file |
| `SHA256SUMS.txt` | Byte-level checksums for verification |

## How to run

```bash
# Install
python -m venv .venv
source .venv/bin/activate         # Linux / macOS
pip install -r requirements.txt

# Quick start — canonical demo (Prisoner's Dilemma)
python examples/run_canonical_demo.py

# Full test suite
python eqgnn_compiler.py --run-tests
ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-tests

# 16-pass internal audit
ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-audit --outdir _audit

# First-principles regressions
python independent_five_pass_audit_v1.py
python independent_five_pass_audit_v2.py

# Bounded architecture generator (experimental)
ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --generate-architectures --outdir _gen

# pytest
pytest tests/
```

## Mathematical-soundness audit status

| Pass | Subject | Result |
|---|---|---|
| M1 / N1 | Formula audit (dimensions, signs) | **PASS** |
| M2 / N2 | Implementation/formula consistency | **PASS** (109+110 module tests + 38+39 first-principles) |
| M3 / N3 | Sheaf / bundle / manifold honesty | **PASS** |
| M4 / N4 | Solver / convergence / theorem claims | **PASS** (none present; explicitly rejected) |
| M5 / N5 | Mathematical traceability | **PASS** |

See `mathematical_soundness_audit.md` for details.

## DOI / reference / provenance audit status

| Audit | Status |
|---|---|
| DOIs found | 1 |
| DOIs resolved | 0 (`10.5281/zenodo.20077010` user-supplied; resolution unverified) |
| References verified | 11 |
| Provenance categories | 5 (peer-reviewed / arxiv-preprint / software-doc / uploaded-artifact / design-choice) |
| Hallucination audit | CLEAN |

See `doi_audit.json`, `reference_audit.json`, `provenance_audit.md`, and `hallucination_prevention_audit.md` for details.

## Cumulative audit footprint

**285 / 285** with `ENABLE_EML_ORACLE=1` (109 default tests + 1 EML-oracle test + 16 internal audit passes via `pass_id` aggregation + 38 v1 regression + 39 v2 regression + best-architecture reproducibility check).

Best architecture (grid_small, default seed): hash `f3f616700b73df22`, score `0.000895`, byte-identical across re-runs.

## Known limitations

1. **DOI not independently verified.** The user-supplied DOI `10.5281/zenodo.20077010` did not return a matching Zenodo record during packaging-time web search. The DOI is included as user-supplied; do not interpret it as scientific validation. If the DOI is a Zenodo-reserved DOI, the user should publish the Zenodo record so the DOI resolves. If it was a typo, the user should correct it across `CITATION.cff`, `.zenodo.json`, `README.md`, `release_manifest.json`, this file, and `examples/run_canonical_demo.py`.
2. **Bundle (BuNN) layer is experimental.** It is a numpy port inspired by an arXiv preprint (Bamberger et al., 2024), not a verified reproduction of the upstream PyTorch reference. Provenance: `arxiv_preprint`.
3. **EML export is symbolic-only.** EML export is **not** a solver, **not** an optimizer, and **not** a convergence proof. The optional EML compiler module is referenced as `arxiv_preprint`-tier provenance for the underlying language and `uploaded_project_artifact` for the companion module.
4. **Architecture generator is empirical, not theoretical.** It finds the best-observed candidate under the specified scoring rule, candidate set, and random seed. It is NOT a universal optimum and does NOT discover universally optimal architectures.

## Request for feedback

This is an **alpha research software** release. Issues, reproducibility reports, and constructive feedback are welcome via the GitHub issue tracker at https://github.com/RFeissIV/eqgnn-compiler.

Specifically helpful feedback:

- Reproducibility reports from clean-environment installs.
- Independent verification of the L_F = δ_F^T δ_F factorization on the 7 demos.
- Independent verification of the L_B = O^T (L_graph ⊗ I_d) O bundle factorization on Stag Hunt.
- Independent verification of the simplex preservation under adversarial inputs.
- Reports of any unsupported overclaims (Nash-solving, convergence-guarantee, universality, theorem, or EML-as-solver) appearing as positive claims anywhere in the source, output, or documentation. These should appear ONLY in REJECTED-claim contexts; a violation would be an audit failure.
