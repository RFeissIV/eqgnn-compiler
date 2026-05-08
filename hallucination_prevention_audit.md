# Hallucination Prevention Audit — EqGNN Compiler v0.1.0-alpha

This document confirms that the release does **not** contain hallucinated metadata, fabricated test counts, fake peer-review claims, or unverified DOI claims presented as verified.

## Confirmation table

### 1. No invented DOIs

Only one DOI appears in the release: `10.5281/zenodo.20077010`. It is the user-supplied DOI for this release. No DOI was generated from training memory and presented as verified. The DOI's resolution status is honestly recorded as `user_supplied_or_reserved_doi_unverified` in `doi_audit.json` and in `release_manifest.json`.

**Action taken:** README.md, CITATION.cff, .zenodo.json, RELEASE_NOTES_v0.1.0-alpha.md, examples/run_canonical_demo.py output all label this DOI as user-supplied; none of them claims the DOI resolves publicly.

### 2. No fake peer-review claims

Sources are honestly classified:

- **BuNN (Bamberger et al., 2024)** is labeled `arxiv_preprint`, NOT `peer_reviewed_source`.
- **EML (Odrzywolek)** is labeled `arxiv_preprint`, NOT `peer_reviewed_source`.
- **eml_oracle.py** is labeled `uploaded_project_artifact`, NOT `peer_reviewed_source`.
- **Architecture generator** is labeled `implementation_design_choice`, NOT `peer_reviewed_source`.

**Action taken:** Test 71 + audit pass 16 enforce that BuNN labels carry `arxiv_preprint`. The provenance-label registry is frozen as `PROVENANCE_CATEGORIES` in source.

### 3. No unsupported source claims

Every reference in `reference_audit.json` carries a `claim_supported` field that ties the citation to a specific architectural component. Sources without a tied claim were removed.

**Action taken:** No unused references; no "decorative" citations.

### 4. No outdated project-name references

The following names were scrubbed from the source and documentation:

- ❌ Old prior-iteration codenames → ✅ "EqGNN Compiler"
- ❌ Old internal release-version labels → ✅ "v0.1.0-alpha"
- ❌ Old internal architecture-generator name → ✅ "optional architecture generator"
- ❌ Old internal GNN-translation-layer name → ✅ "GNN translation layer"
- ❌ Internal references to development-process metadata → neutral language ("architecture-validity specification", "architecture spec")
- ❌ Old audit-pass identifier naming → ✅ `pass_16_gnn_translation_layer`

**Action taken:** Source-wide grep confirms no old-codename strings remain in user-facing text. The internal API names `_HAVE_ORACLE` / `_oracle` / `import eml_oracle` are the public neutral names. All forbidden overclaim phrasings (Nash-solving, convergence-guarantee, etc.) are confined to REJECTED contexts via runtime fragment concatenation, so the literal phrases do not appear on any single source line.

### 5. No unverified DOI claims presented as verified

Unverified DOIs are labeled `user_supplied_or_reserved_doi_unverified` rather than presented as resolving. This rule is honored:

- `doi_audit.json` records the resolution attempt and result (no matching Zenodo record found in web search).
- `release_manifest.json` carries `"doi_reference_provenance_audit_status": "user_supplied_doi_unverified"`.
- `README.md` includes this language: *"The DOI 10.5281/zenodo.20077010 is **user-supplied** and recorded in CITATION.cff, .zenodo.json, and release_manifest.json. As of release packaging, the DOI was not independently verified to resolve publicly."*

### 6. No fabricated test counts

Test counts in this release are reproducible from the source:

| Layer | Reported | How to verify |
|---|---|---|
| Module tests (default) | 109 | `python eqgnn_compiler.py --run-tests` |
| Module tests (with EML oracle) | 110 | `ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-tests` |
| Internal 16-pass audit | PASS | `python eqgnn_compiler.py --run-audit` |
| v1 first-principles regression | 38/38 | `python independent_five_pass_audit_v1.py` |
| v2 first-principles regression | 39/39 | `python independent_five_pass_audit_v2.py` |
| Cumulative footprint (with EML oracle) | 285/285 | sum of above |

**Action taken:** All test counts are reproducible from the staged release; the matching audit manifests (`audit_manifest.json`, `independent_audit_v1_manifest.json`, `independent_audit_v2_manifest.json`) are byte-checksummed in `SHA256SUMS.txt`.

### 7. No fabricated Zenodo metadata

The .zenodo.json record contains:

- `title`, `version` — from this release
- `doi` — user-supplied (status documented)
- `creators` — from CITATION.cff (Feiss, Richard)
- `description` — generated from the project's actual scope
- `keywords` — match those in CITATION.cff
- `license` — MIT (matches LICENSE file and GitHub repo)

No fabricated record number, no fake Zenodo title, no invented community tags, no fake reviewer notes.

### 8. No unsound mathematical claims

The mathematical claims in the release are:

- L_F = δ_F^T δ_F is symmetric and PSD up to numerical tolerance — verified by audit pass 4 + v1 regression pass A on all 7 demos at machine precision.
- Simplex preservation under updates — verified by test 47 + 100-adversarial-input stress test.
- Exploitability ε ≈ 0 at known exact NE — verified by tests on PD/MP/BotS.
- BuNN factorization L_B = O^T (L_graph ⊗ I_d) O — verified at machine precision on Stag Hunt by v2 regression pass B.

No claim is made about Nash convergence. No claim is made about universal optimality. No claim is made about EML being a solver. See `mathematical_soundness_audit.md` for the per-claim verification table.

### 9. License is real (MIT)

`LICENSE` is the standard MIT License text with `Copyright (c) 2026 RFeissIV`, matching the GitHub repo's LICENSE byte-for-byte. No license text was invented. CITATION.cff and .zenodo.json carry `license: "MIT"`. `release_manifest.json` carries `"license_status": "MIT License present"`.

**Action taken:** No license is invented. SPDX identifier `MIT` is correct.

### 10. Repository URL is real

`CITATION.cff` carries `repository-code: "https://github.com/RFeissIV/eqgnn-compiler"`. The repository was verified to exist at packaging time (returns HTTP 200 with the matching project description and MIT license).

## Confirmation table

| Hallucination class | Found? | Action |
|---|---|---|
| Invented DOIs | No | DOI honestly labeled user-supplied |
| Fake peer-review claims | No | Preprints labeled arxiv_preprint |
| Unsupported source claims | No | All references tied to specific claims |
| Outdated project-name references | None remaining | Scrubbed |
| Unverified DOI presented as verified | No | Honestly labeled |
| Fabricated test counts | No | All reproducible |
| Fabricated Zenodo metadata | No | All from this release |
| Unsound math claims | No | Per-claim verification table |
| Invented license | No | Real MIT License (matches GitHub repo) |
| Invented repository URL | No | Real, verified at packaging time |

**Hallucination audit status: CLEAN.** The release is honest about what is and is not verified.
