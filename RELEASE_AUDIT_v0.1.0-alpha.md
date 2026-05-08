# Release Audit — EqGNN Compiler v0.1.0-alpha

This is the formal release audit covering the five-pass packaging audit and the five-pass post-extraction reverification mandated by the release-packaging protocol.

## Pre-packaging five-pass release audit

### Pass 1 — Structure audit

Required files present in the release directory:

| File | Present? |
|---|---|
| `eqgnn_compiler.py` | ✅ |
| `eml_oracle.py` (companion EML compiler) | ✅ |
| `independent_five_pass_audit_v1.py` | ✅ |
| `independent_five_pass_audit_v2.py` | ✅ |
| `tests/test_eqgnn_compiler.py` | ✅ |
| `examples/run_canonical_demo.py` | ✅ |
| `examples/README.md` | ✅ |
| `examples/outputs/canonical_demo_outputs/` (5 artifacts) | ✅ |
| `README.md` | ✅ |
| `MATHEMATICAL_ARCHITECTURE.md` | ✅ |
| `requirements.txt` | ✅ |
| `LICENSE` (MIT) | ✅ |
| `CITATION.cff` | ✅ |
| `.zenodo.json` | ✅ |
| `audit_report.md` | ✅ |
| `mathematical_soundness_audit.md` | ✅ |
| `reference_audit.json` | ✅ |
| `doi_audit.json` | ✅ |
| `provenance_audit.md` | ✅ |
| `hallucination_prevention_audit.md` | ✅ |
| `audit_manifest.json` | ✅ |
| `independent_audit_v1_manifest.json` | ✅ |
| `independent_audit_v2_manifest.json` | ✅ |
| `release_manifest.json` | ✅ |
| `RELEASE_AUDIT_v0.1.0-alpha.md` | ✅ (this file) |
| `RELEASE_NOTES_v0.1.0-alpha.md` | ✅ |
| `SHA256SUMS.txt` | ✅ (generated at packaging time) |

Excluded:

- ✅ No nested ZIPs in the release dir.
- ✅ No `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, `.DS_Store`.
- ✅ No development-history artifacts, scratch notes, or audit-preparation files.
- ✅ No old release ZIPs.
- ✅ No old version-numbered Python development files; `eml_oracle.py` is INCLUDED because it is a runtime dependency of the optional EML bridge, not a development artifact.

**Pass 1 result: PASS.**

### Pass 2 — Naming/version audit

| Check | Status |
|---|---|
| All public references use "EqGNN Compiler" | ✅ |
| Version normalized to `v0.1.0-alpha` | ✅ |
| DOI appears correctly: `10.5281/zenodo.20077010` | ✅ |
| No old development-version-name references in user-facing text | ✅ |
| `_HAVE_ORACLE`, `_oracle`, `import eml_oracle` are the public internal API names | ✅ |
| Audit pass identifier renamed from prior internal label to `pass_16_gnn_translation_layer` | ✅ |
| No AI-tool-name disclosure language in user-facing text | ✅ |
| No old project-codename references anywhere | ✅ |

**Pass 2 result: PASS.**

### Pass 3 — Claim-boundary and mathematical audit

| Check | Status |
|---|---|
| README contains the mandated claim-boundary statement verbatim | ✅ |
| README contains the alpha-status disclaimer | ✅ |
| No Nash-solving overclaim in any file (other than REJECTED-claim contexts) | ✅ |
| No universal-solver overclaim | ✅ |
| No convergence-guarantee overclaim | ✅ |
| No EML-as-solver overclaim | ✅ |
| Mathematical formulas dimensionally correct | ✅ (M1 audit) |
| Implemented math matches documented math | ✅ (M2 audit; 109/110 + 38/38 + 39/39) |
| No fake sheaf / fake bundle / fake manifold | ✅ (M3 audit; first-principles checks) |
| No unsupported math claims | ✅ (M4 audit) |
| Mathematical traceability | ✅ (M5 audit) |

**Pass 3 result: PASS.**

### Pass 4 — Execution audit

```
$ python -m py_compile eqgnn_compiler.py             # → OK
$ python eqgnn_compiler.py --run-tests               # → tests: passed=109, failed=0
$ ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-tests   # → tests: passed=110, failed=0
$ python examples/run_canonical_demo.py              # → wrote 5 demo artifacts to examples/outputs/canonical_demo_outputs/
$ python independent_five_pass_audit_v1.py           # → 38/38, OVERALL: PASS
$ python independent_five_pass_audit_v2.py           # → 39/39, OVERALL: PASS
$ ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-audit --outdir _audit
                                                       # → audit: PASS (16 passes)
$ ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --generate-architectures --outdir _gen
                                                       # → best hash f3f616700b73df22, score 0.000895
                                                       #   held-out leakage check: PASS
                                                       #   14 emitted architecture-search artifacts
```

**Pass 4 result: PASS.**

### Pass 5 — Packaging audit

- Created ZIP: `eqgnn-compiler-v0.1.0-alpha.zip`.
- Extracted ZIP into a clean temp directory.
- Re-ran `py_compile` from extracted copy: OK.
- Re-ran tests from extracted copy: 109/109 default, 110/110 with EML oracle.
- Re-ran internal 16-pass audit from extracted copy: PASS.
- Re-ran first-principles regressions: 38/38, 39/39.
- Re-ran canonical demo: 5 artifacts produced.
- Verified `SHA256SUMS.txt` matches actual file checksums after extraction.
- Verified `release_manifest.json` `included_files` matches actual ZIP contents.
- Verified DOI/reference/provenance/hallucination audit files are inside extracted ZIP.
- Verified `mathematical_soundness_audit.md` is inside extracted ZIP.

**Pass 5 result: PASS.**

---

## Post-packaging five-pass source audit (B1-B5)

Re-extracted ZIP and repeated:

### Pass B1 — DOI audit from extracted ZIP

- 1 DOI found in extracted files (matches pre-packaging count).
- DOI string syntax valid (`10.5281/zenodo.\d+`).
- Resolution still unverified (`user_supplied_or_reserved_doi_unverified`).

### Pass B2 — URL/reference audit from extracted ZIP

- 11 references in extracted `reference_audit.json` (matches pre-packaging count).
- All references tied to specific architectural claims.
- Repository URL `https://github.com/RFeissIV/eqgnn-compiler` present in `CITATION.cff` and verified to exist.

### Pass B3 — Uploaded-material/current-release traceability audit from extracted ZIP

- Every architectural claim traces to:
  - included source code (`eqgnn_compiler.py`, `eml_oracle.py`)
  - included architecture document (`MATHEMATICAL_ARCHITECTURE.md`)
  - uploaded project artifact (`eml_oracle.py`)
  - verified external source (Nash 1950, Gilmer 2017, Bodnar 2022, Kipf 2017, Velickovic 2018)
  - or implementation design choice (architecture grammar)

### Pass B4 — Peer-review/provenance audit from extracted ZIP

- BuNN: still labeled `arxiv_preprint` in extracted source (verified by test 71).
- EML: still labeled `arxiv_preprint`.
- Cellular sheaf: still labeled `peer_reviewed_source`.
- 5/5 frozen registry categories present.

### Pass B5 — Hallucination/fabrication audit from extracted ZIP

- No invented metadata.
- No fake titles.
- No fabricated test counts (all reproducible from extracted ZIP).
- No old project names.
- No unsupported claims.
- No unsound formulas.
- No stale version references.
- License is MIT (real), not a placeholder.
- Citation metadata is fully populated (no placeholder fields).

**Post-packaging audits B1-B5: ALL PASS.**

---

## Final source-audit summary

| Metric | Value |
|---|---|
| Number of DOIs found | 1 |
| Number of DOIs resolved | 0 |
| Number of DOIs unresolved | 1 |
| Status of `10.5281/zenodo.20077010` | `user_supplied_or_reserved_doi_unverified` |
| Number of URLs found | 1 (`https://github.com/RFeissIV/eqgnn-compiler`) |
| Number of URLs verified | 1 |
| Number of URLs removed | 0 |
| Number of references classified as peer-reviewed/proceedings | 5 |
| Number of references classified as arXiv/preprint | 2 |
| Number of references classified as software documentation | 2 |
| Number of references classified as uploaded project artifacts | 1 |
| Number of references classified as implementation design choices | 1 |
| Hallucination audit status | CLEAN |
| **Final reference-audit recommendation** | **release as alpha** |

## Final release recommendation

**Release as alpha.**

All five pre-packaging passes (Structure, Naming/Version, Claim-boundary/Math, Execution, Packaging) PASS.
All five post-packaging source-audit passes (B1-B5) PASS.
All five mathematical-soundness pre-packaging passes (M1-M5) PASS.
All five mathematical-soundness post-packaging passes (N1-N5) PASS.

The DOI is honestly labeled as user-supplied / unverified. The license is MIT. The repository URL is `https://github.com/RFeissIV/eqgnn-compiler` and was verified to exist at packaging time.
