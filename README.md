# EqGNN Compiler v0.1.0-alpha

EqGNN Compiler is an alpha research-software prototype that compiles finite-game payoff/equilibrium structure into auditable, sheaf-structured, simplex-preserving GNN update rules.

## Status

**Alpha research prototype.** EqGNN Compiler is alpha research software. Results should be treated as experimental and independently verified.

## Claim boundary

This project does not prove that GNNs solve Nash equilibria. It implements a traceable research-software prototype for compiling finite-game payoff/equilibrium structure into sheaf-structured, simplex-preserving GNN update rules and auditing the resulting dynamics with equilibrium-relevant metrics.

## What it does

- parses finite normal-form games (m × n, with full sheaf support up to 4 × 4 and full optional EML bridge support at 2 × 2);
- validates candidate equilibria where provided, using a configurable approximate-equilibrium tolerance τ;
- computes equilibrium-relevant metrics (exploitability, unilateral deviation gains, CCE-style gap, simplex violation, distance to a candidate equilibrium, stability, finite-output checks, runtime);
- constructs player-action graphs from finite games;
- builds cellular-sheaf compatibility / Laplacian operators with explicit node stalks, edge stalks, restriction maps, coboundary δ_F, and L_F = δ_F^T δ_F;
- runs simplex-preserving update dynamics via softmax / projected updates;
- writes audit artifacts (JSON, CSV, LaTeX, Markdown) for every computed quantity, with provenance labeling;
- (optionally) generates and benchmarks candidate update-rule architectures from a bounded grammar, with a mandatory typed intermediate representation (`GNN_IR`) before code emission;
- (optionally) exports a structural EML expression tree of the generated message/update rule for symbolic auditability.

## What it does not do

- does not prove GNNs solve Nash equilibria;
- does not guarantee convergence;
- does not replace established equilibrium solvers such as Nashpy, Gambit, or OpenSpiel;
- does not claim peer-reviewed validation;
- the Zenodo DOI does not imply scientific validation;
- the GitHub release does not imply scientific validation;
- arXiv references do not imply peer review.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate         # Linux / macOS
# .\.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

The compiler is numpy-only by default. The optional EML bridge (gated behind `ENABLE_EML_ORACLE=1`) ships its companion module `eml_oracle.py` in this package.

## Quick start

```bash
# Run the canonical demo (Prisoner's Dilemma, simplex-preserving update,
# emits all audit artifacts to ./examples/outputs/)
python examples/run_canonical_demo.py

# Run the built-in test suite (109 default + 1 oracle-gated = 110 total)
python eqgnn_compiler.py --run-tests
ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-tests

# Run the full 7-demo pipeline + 16-pass audit
python eqgnn_compiler.py --run-demos --outdir _demos
python eqgnn_compiler.py --run-audit --outdir _audit

# (Experimental) bounded architecture generator with held-out family eval
python eqgnn_compiler.py --generate-architectures --outdir _gen
```

## Expected outputs

- `examples/outputs/canonical_demo_outputs/` — Prisoner's Dilemma demo: `equilibrium_signature.json`, `player_action_graph.json`, `sheaf_laplacian.npy`, `audit_metrics.csv`, `demo_results.json`.
- `_audit/audit_manifest.json` — 16-pass internal audit report.
- (with `--generate-architectures`) `_gen/v3_architecture_search/gnn_ir.json`, `generated_equations.tex`, `generated_code_plan.json`, `best_generated_gnn_module.py`, plus search-summary, leakage-check, and claim-boundary outputs.

## Citation

If you use EqGNN Compiler, please cite:

> Feiss, R. (2026). *EqGNN Compiler v0.1.0-alpha* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20077010

A `CITATION.cff` file is included for GitHub's citation widget. The DOI `10.5281/zenodo.20077010` is **user-supplied** and was not independently verified to resolve publicly at packaging time. If the Zenodo record is reserved but not yet published, the DOI will resolve once the record is published. See `doi_audit.json` for the verification status.

## License

MIT License. See `LICENSE`.

## What is and is not implemented

- ✅ Cellular sheaf with full stalks, restriction maps, coboundary δ_F, and Laplacian L_F = δ_F^T δ_F.
- ✅ Simplex-preserving update via softmax / projected gradient.
- ✅ All seven canonical demos: Prisoner's Dilemma (2×2), Stag Hunt (2×2), Matching Pennies (2×2), Battle of the Sexes (2×2), Rock–Paper–Scissors (3×3), Chicken (3×2), Extended Pennies (2×3).
- ✅ Optional architecture generator with a mandatory typed `GNN_IR` between spec and code.
- ⚠️ Optional bundle-neural-network (BuNN) layer is **experimental**: it is a numpy port inspired by an arXiv preprint (Bamberger et al., 2024), not a verified reproduction of the upstream PyTorch reference; provenance category is `arxiv_preprint`, not `peer_reviewed_source`.
- ⚠️ Optional EML symbolic export is **experimental and audit-only**: when `ENABLE_EML_ORACLE=1` is set and a Tier-1 (2×2) game is given, the companion EML-oracle module (shipped as `eml_oracle.py`) is loaded and produces a structural expression-tree dump. EML is **not** a solver. Provenance category is `arxiv_preprint` for the EML preprint and `uploaded_project_artifact` for the companion module.

## Audit and provenance

Every architectural component carries a provenance label drawn from a frozen 5-category registry: `peer_reviewed_source`, `arxiv_preprint`, `software_documentation`, `uploaded_project_artifact`, `implementation_design_choice`. Audit reports list rejected claims (Nash-solving, convergence guarantees, universal optimality, EML-as-solver, fake sheaf, fake bundle) verbatim and assert their absence in output.

See `audit_report.md`, `release_manifest.json`, `mathematical_soundness_audit.md`, `reference_audit.json`, `doi_audit.json`, `provenance_audit.md`, and `hallucination_prevention_audit.md` for the audit trail.

## Pre-packaging audit footprint (this release)

| Layer | Result |
|---|---|
| `python -m py_compile eqgnn_compiler.py` | OK |
| Module tests (default mode) | 109 / 109 |
| Module tests (`ENABLE_EML_ORACLE=1`) | 110 / 110 |
| Internal 16-pass audit | PASS |
| First-principles independent regression v1 | 38 / 38 |
| First-principles independent regression v2 | 39 / 39 |
| Cumulative footprint (with EML oracle) | 285 / 285 |
