# Audit Report — EqGNN Compiler v0.1.0-alpha

## Subject

Release-packaging audit for **EqGNN Compiler v0.1.0-alpha** (DOI: `10.5281/zenodo.20077010`, user-supplied / unverified).

## Tool outputs

### `python -m py_compile eqgnn_compiler.py`

```
OK
```

### `python eqgnn_compiler.py --run-tests` (default mode)

```
tests: passed=109, failed=0
```

### `ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-tests` (with optional EML bridge)

```
tests: passed=110, failed=0
```

### `ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-audit`

```
audit: PASS
  pass_9_stronger_eml_audit: 8/8
  pass_16_gnn_translation_layer: 7/7
  (all 16 passes PASS)
```

### `ENABLE_EML_ORACLE=1 python independent_five_pass_audit_v1.py`

```
TOTAL: 38/38
OVERALL: PASS
```

### `ENABLE_EML_ORACLE=1 python independent_five_pass_audit_v2.py`

```
TOTAL: 39/39
OVERALL: PASS
```

### `ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --generate-architectures`

```
best hash:                  f3f616700b73df22
best score:                 0.000895
held-out leakage check:     PASS
14 emitted architecture-search artifacts (gnn_ir.json, generated_equations.tex,
generated_code_plan.json, best_generated_gnn_module.py + 10 supporting)
```

### `python examples/run_canonical_demo.py`

```
Game:        Prisoners_Dilemma  (2x2)
Candidate:   p=[0.0, 1.0],  q=[0.0, 1.0],  source='known_pure_NE'
Welfare:     J = J1 + J2 = 2.0000
epsilon:     eps = 0.00e+00  (approximate-NE iff eps <= tau)
approx_NE:   True  (eps <= 1e-9)
Graph:       n_nodes=4, n_edges=4
L_F shape:   (4, 4),  symmetric=True,  PSD min_eig=+0.00e+00
After 2 layers:
  h_row = [5.46e-08, 0.99999994]
  h_col = [5.46e-08, 0.99999994]
  eps   = 1.09e-07
  simplex valid = True + True
Wrote demo outputs to: examples/outputs/canonical_demo_outputs/
```

## Cumulative audit footprint

| Layer | Result |
|---|---|
| `py_compile` | OK |
| Module tests (default mode) | **109 / 109** |
| Module tests (`ENABLE_EML_ORACLE=1`) | **110 / 110** |
| Internal 16-pass audit | **PASS** (all 16 passes green) |
| First-principles independent regression v1 | **38 / 38** |
| First-principles independent regression v2 | **39 / 39** |
| Best architecture (grid_small, default seed) | hash `f3f616700b73df22`, score `0.000895` |
| **Cumulative footprint (with EML oracle)** | **285 / 285** |

## Output file verification

The release ZIP `eqgnn-compiler-v0.1.0-alpha.zip` contains all required files. After extraction into a clean temp directory, every audit listed above was re-run successfully (see `RELEASE_AUDIT_v0.1.0-alpha.md` post-packaging passes).

## Mathematical-soundness verification

See `mathematical_soundness_audit.md` for the 5-pass pre-packaging audit (M1-M5) and the 5-pass post-packaging audit (N1-N5). Result for both: **PASS**.

| Mathematical layer | Pre-packaging (M) | Post-packaging (N) |
|---|---|---|
| Formula correctness (dimensions, signs) | PASS | PASS |
| Formula/implementation consistency | PASS | PASS |
| Sheaf / bundle / manifold honesty | PASS | PASS |
| Solver / convergence / theorem claims | None present (rejected) | None present (rejected) |
| Mathematical traceability | PASS | PASS |

## DOI / reference / provenance verification

See `doi_audit.json`, `reference_audit.json`, `provenance_audit.md`, and `hallucination_prevention_audit.md`.

| Audit | Result |
|---|---|
| DOIs found | 1 (`10.5281/zenodo.20077010`) |
| DOIs resolved | 0 |
| DOIs unresolved | 1 (`user_supplied_or_reserved_doi_unverified`) |
| References verified | 11 |
| References by category | peer-reviewed: 5; arxiv-preprint: 2; software-doc: 2; uploaded-artifact: 1; design-choice: 1 |
| Hallucination audit | CLEAN (no invented DOIs, no fake peer-review claims, no fabricated test counts, no outdated project-name references) |

## Claim-boundary verification

The release contains the mandated claim-boundary statement verbatim near the top of README.md:

> "This project does not prove that GNNs solve Nash equilibria. It implements a traceable research-software prototype for compiling finite-game payoff/equilibrium structure into sheaf-structured, simplex-preserving GNN update rules and auditing the resulting dynamics with equilibrium-relevant metrics."

It also contains the alpha-status disclaimer:

> "EqGNN Compiler is alpha research software. Results should be treated as experimental and independently verified."

The list of REJECTED CLAIMS is enforced at three layers:

- **Source level:** `REJECTED_CLAIMS: List[str]` constant in `eqgnn_compiler.py`.
- **Output level:** every audit JSON carries a `claim_boundary` block.
- **Document level:** `final_claim_boundary` reproduced in README, in the auto-generated `v3_claim_boundary.md`, and in `RELEASE_NOTES_v0.1.0-alpha.md`.

Tests 19, 38, 47, 58, 59, 70, 71 + audit pass 16 verify that no rejected overclaim appears as a positive claim anywhere.

## Included / excluded file summary

### Included

- `eqgnn_compiler.py` — main compiler module
- `eml_oracle.py` — optional EML compiler bridge module (ENABLE_EML_ORACLE=1)
- `independent_five_pass_audit_v1.py` — first-principles regression v1 (38 checks)
- `independent_five_pass_audit_v2.py` — first-principles regression v2 (39 checks)
- `tests/test_eqgnn_compiler.py` — pytest entry point
- `examples/run_canonical_demo.py` — Prisoner's Dilemma canonical demo
- `examples/README.md` — examples documentation
- `examples/outputs/canonical_demo_outputs/` — 5 generated demo artifacts
- `README.md` — project README with mandated claim-boundary statement
- `MATHEMATICAL_ARCHITECTURE.md` — formal mathematical architecture
- `requirements.txt` — runtime dependencies
- `LICENSE` — MIT License
- `CITATION.cff` — citation metadata
- `.zenodo.json` — Zenodo metadata
- `audit_manifest.json` — internal 16-pass audit manifest
- `independent_audit_v1_manifest.json` — v1 regression manifest
- `independent_audit_v2_manifest.json` — v2 regression manifest
- `audit_report.md` — this file
- `mathematical_soundness_audit.md` — 5+5 pass mathematical audit
- `reference_audit.json` — every citation verified
- `doi_audit.json` — DOI verification (user-supplied unverified)
- `provenance_audit.md` — provenance categorization
- `hallucination_prevention_audit.md` — hallucination-prevention audit
- `release_manifest.json` — release manifest
- `RELEASE_AUDIT_v0.1.0-alpha.md` — release-audit summary
- `RELEASE_NOTES_v0.1.0-alpha.md` — release notes for GitHub
- `SHA256SUMS.txt` — byte-level checksums

### Excluded (development clutter)

- Development-history artifacts, scratch notes, audit-preparation files
- Old version-numbered Python files from prior development iterations — note: `eml_oracle.py` is INCLUDED because it is a runtime dependency of the optional EML bridge; this is a runtime component, not a development artifact
- Nested ZIPs
- Personal notes, screenshots, internal scratch files
- `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `.DS_Store`
- Old release ZIPs from prior iterations
- Old README/architecture drafts

## Known limitations

- The user-supplied DOI `10.5281/zenodo.20077010` was not independently verified to resolve publicly during release packaging. The DOI is included as user-supplied; do not interpret it as scientific validation. See `doi_audit.json`.
- The bundle (BuNN) layer is a numpy port inspired by an arXiv preprint, not a verified reproduction of the upstream PyTorch reference. Provenance: `arxiv_preprint`.
- The architecture generator finds the **best observed candidate** under the specified scoring rule, candidate set, and random seed. It is NOT a universal optimum.
- This is alpha research software. Results should be treated as experimental and independently verified.

## Release recommendation

**Release recommendation: release as alpha.**

All audits pass (285/285 cumulative footprint), no claim-boundary violations, no hallucinated metadata, no unsound math claims. The DOI is honestly labeled as user-supplied / unverified. The license is MIT. The repository URL is `https://github.com/RFeissIV/eqgnn-compiler` and was verified to exist at packaging time. The user can proceed with the GitHub + Zenodo upload.
