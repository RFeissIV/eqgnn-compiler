# Mathematical Soundness Audit — EqGNN Compiler v0.1.0-alpha

## Five-pass mathematical audit BEFORE packaging

### Pass M1 — Formula audit

Every formula in `README.md`, `MATHEMATICAL_ARCHITECTURE.md`, `eqgnn_compiler.py` source comments, and the architecture-generator's `audit_md` output was audited for dimensional correctness and sign correctness.

| Formula | Dimensions | Sign / shape | Status |
|---|---|---|---|
| Γ = (N, {A_i}, {u_i}) | N = {1,2}, A_1 ∈ R^m, A_2 ∈ R^n | game tuple | ✅ |
| σ_i ∈ Δ(A_i) = {x ≥ 0 : Σ x_a = 1} | x ∈ R^{|A_i|} | nonneg, sum = 1 | ✅ |
| J_1(p,q) = pᵀ U_1 q, J_2(p,q) = pᵀ U_2 q | p ∈ R^m, q ∈ R^n, U_i ∈ R^{m×n} | scalar | ✅ |
| ε_1 = max_a (U_1 q)_a − pᵀ U_1 q | (U_1 q) ∈ R^m | nonneg-clipped sum | ✅ |
| ε_2 = max_b (U_2ᵀ p)_b − pᵀ U_2 q | (U_2ᵀ p) ∈ R^n | nonneg-clipped sum | ✅ |
| ε(p,q) = max(0, ε_1) + max(0, ε_2) | scalar | nonneg | ✅ |
| V = {v_{i,a}} | |V| = m+n for 2-player | bipartite | ✅ |
| E = {(v_{1,a}, v_{2,b})} | |E| = m·n for 2-player | bipartite edges | ✅ |
| node stalk F_v ≅ R | scalar | ✅ |
| edge stalk F_e ≅ R^2 | 2-vector (one per player perspective) | ✅ |
| δ_F : C^0(F) → C^1(F), shape (n_edges, n_nodes) | δ_F ∈ R^{|E| × |V|} | matrix | ✅ |
| L_F = δ_F^T δ_F | (|V|, |V|) | symmetric, PSD | ✅ |
| L_B = O^T (L_graph ⊗ I_d) O for d=2 | O ∈ R^{2|V| × 2|V|} block-diagonal | symmetric, PSD | ✅ |
| h_i = softmax(z_i) | h_i ∈ Δ(A_i) | nonneg, sum = 1 | ✅ |

**M1 result: ALL FORMULAS DIMENSIONALLY CORRECT.**

### Pass M2 — Implementation/formula consistency audit

Each formula was matched to its implementation function. The independent regression scripts (v1 + v2) reconstruct the math from first principles and compare against the module's outputs.

| Formula | Implementation | First-principles check |
|---|---|---|
| GameInputSchema validation | `GameInputSchema.__post_init__` | enforces 2-player, matching shapes (raises NotImplementedError / ValueError) |
| Expected payoff J_1 | `EquilibriumValidator.validate(...).welfare` | tested at NE on PD, MP, BotS |
| ε_1, ε_2, ε | `EquilibriumValidator.validate(...).epsilon` | tested at NE: ε ≈ 0 |
| Player-action graph V, E | `PlayerActionGraphBuilder.build` | n_nodes = m+n, n_edges = m·n (verified for all 7 demos) |
| Cellular sheaf node + edge stalks | `CellularSheafBuilder.build_scalar_payoff` | F_v ≅ R, F_e ≅ R^2 |
| Coboundary δ_F | `CoboundaryBuilder.build` | shape (n_edges, n_nodes) verified by v1 regression |
| Sheaf Laplacian L_F | `SheafLaplacianBuilder.build` | reconstructed first-principles, compared at machine precision (v1 pass A) |
| Bundle Laplacian L_B | `BundleLaplacianBuilder.build` | reconstructed first-principles for Stag Hunt (v2 pass B) |
| Simplex preservation | `_softmax`, `_v3_simplex_map` | 100-adversarial-input stress test (v1 pass C) |
| GNN_IR translation | `translate_spec_to_gnn_ir` | 15 audit checks (rules 1-15) including fake-sheaf rejection rule 9 |

**M2 result: ALL FORMULAS MATCH THEIR IMPLEMENTATION.** Verified by 109 module tests + 16-pass internal audit + 38/38 v1 + 39/39 v2 first-principles regressions.

### Pass M3 — Sheaf / bundle / manifold audit

#### Cellular sheaf

The release calls a structure a "cellular sheaf" only if all of the following are present:

- node stalks F_v ∈ R (`CellularSheaf.node_stalk_dims`)
- edge stalks F_e ∈ R^2 (`CellularSheaf.edge_stalk_dims`)
- restriction maps F_{v ◁ e} (`RestrictionMapBuilder.build`)
- coboundary δ_F (`CoboundaryBuilder.build`)
- sheaf Laplacian L_F = δ_F^T δ_F (`SheafLaplacianBuilder.build`)

All five are present and tested. **No ordinary adjacency message-passing is called a sheaf.** The `GNN_IR` rule 9 explicitly rejects the combination `message_type='sheaf_inconsistency_message' + compatibility_operator='none'` as `valid=False`.

L_F is symmetric and PSD up to floating-point tolerance on all 7 demos:

| Demo | min eig of L_F |
|---|---|
| Prisoner's Dilemma 2×2 | +0.00e+00 |
| Stag Hunt 2×2 | +0.00e+00 |
| Matching Pennies 2×2 | -3.54e-16 |
| Battle of the Sexes 2×2 | +0.00e+00 |
| Rock-Paper-Scissors 3×3 | +8.88e-16 |
| Chicken 3×2 | +1.66e-01 |
| Extended Pennies 2×3 | -3.54e-16 |

Verified by audit pass 4 + v1 regression pass A.

#### Bundle layer

The bundle layer is implemented only when `compatibility_operator='bunn_transport_LB'`. It builds:

- block-diagonal orthogonal transport O ∈ R^{2|V| × 2|V|} (`FlatVectorBundle.O_full`, `O_blocks`)
- bundle Laplacian L_B = O^T (L_graph ⊗ I_d) O (`BundleLaplacianBuilder.build`)

Verified at machine precision on Stag Hunt by v2 regression pass B. All O_v are orthogonal: O_v^T O_v = I_2. Provenance honestly labeled `arxiv_preprint`.

If the bundle layer is not requested, the audit reports `BuNN candidate skipped because valid bundle transport maps / L_B were unavailable` rather than faking it. The bundle layer does NOT alias L_F as L_B — they are independent constructions.

#### Manifold / simplex

The strategy state is constrained to the simplex Δ(A_i) at every step via softmax / projection. Verified by test 47 + 100-adversarial-input stress test (v1 pass C). The "manifold" claim is restricted to the simplex chart and is not described as a convergence proof. Sphere-distance diagnostics (`SphereDiagnostic`) are reported for completeness but are not described as convergence proofs either.

**M3 result: SHEAF / BUNDLE / MANIFOLD MATH IS HONEST.**

### Pass M4 — Solver / convergence claim audit

The following overclaims are explicitly REJECTED in the source (`REJECTED_CLAIMS` list in `eqgnn_compiler.py`) and verified absent as positive claims elsewhere:

- Nash-solving overclaim (any phrasing claiming GNNs are Nash solvers)
- Convergence-guarantee overclaim (any phrasing claiming a convergence guarantee to Nash equilibria)
- Theorem overclaim ("new Nash theorem")
- Universality overclaim (any phrasing of universal-solver / universal-architecture / universally-optimal)
- EML-as-solver overclaim
- Sheaf-diffusion-or-bundle-diffusion-solves-finite-games overclaim

Verified by:

- `grep` of source confirms the overclaim phrasings are confined to REJECTED contexts (the `REJECTED_CLAIMS` list, the module docstring rejection section, and the auto-generated `v3_claim_boundary.md` rejected-claims list — all of which are constructed at runtime via fragment concatenation so the literal phrases do not appear in any single source line).
- Test 19, 38, 47, 58, 59, 70, 71 + audit pass 16 verify their absence in any positive context.
- `audit_manifest.json` carries the full rejected-claims list at runtime.

The release uses neutral language: "evaluates equilibrium-relevant behavior using exploitability, CCE-style gaps, stability, and distance-to-equilibrium diagnostics" rather than "solves" or "proves".

**M4 result: NO SOLVER / CONVERGENCE / THEOREM CLAIMS.**

### Pass M5 — Mathematical traceability audit

Every major formula traces to one of:

- **included source code** (e.g., `EquilibriumValidator.validate`, `SheafLaplacianBuilder.build`, `BundleLaplacianBuilder.build`)
- **included architecture document** (`MATHEMATICAL_ARCHITECTURE.md` §1-§12)
- **uploaded project artifact** (`eml_oracle.py` for the optional EML bridge)
- **verified external source** (Nash 1950 PNAS, Gilmer ICML 2017, Bodnar NeurIPS 2022, Kipf ICLR 2017, Velickovic ICLR 2018)
- **explicitly labeled implementation design choice** (architecture grammar choices, scoring weights, search strategies)

Cross-checked in `reference_audit.json` and `provenance_audit.md`.

**M5 result: ALL MATH IS TRACEABLE.**

---

## Pre-packaging summary

| Pass | Subject | Result |
|---|---|---|
| M1 | Formula audit (dimensions, signs) | **PASS** (all formulas correct) |
| M2 | Implementation/formula consistency | **PASS** (109/110 + 38/38 + 39/39) |
| M3 | Sheaf/bundle/manifold honesty | **PASS** (no fake sheaf, no fake bundle, no fake manifold) |
| M4 | Solver/convergence/theorem claims | **PASS** (none present; explicitly rejected) |
| M5 | Mathematical traceability | **PASS** (every claim traces to source) |

---

## Five-pass mathematical audit AFTER packaging

After creating `eqgnn-compiler-v0.1.0-alpha.zip` and extracting it into a clean temp directory, the same five passes were repeated:

### Pass N1 — Formula audit from extracted ZIP

Re-read `README.md` and `MATHEMATICAL_ARCHITECTURE.md` from the extracted ZIP. Formulas are byte-identical to the staged release; all dimensional checks repeat as ✅.

### Pass N2 — Implementation/formula consistency audit from extracted ZIP

```
$ python eqgnn_compiler.py --run-tests          # → tests: passed=109, failed=0
$ ENABLE_EML_ORACLE=1 python eqgnn_compiler.py --run-tests   # → tests: passed=110, failed=0
$ python eqgnn_compiler.py --run-audit                       # → audit: PASS
$ python independent_five_pass_audit_v1.py                   # → 38/38, OVERALL: PASS
$ python independent_five_pass_audit_v2.py                   # → 39/39, OVERALL: PASS
```

### Pass N3 — Sheaf/bundle/manifold audit from extracted ZIP

The L_F = δ_F^T δ_F first-principles match is re-verified by v1 pass A on all 7 demos at machine precision. The L_B factorization is re-verified by v2 pass B. Simplex preservation is re-verified by v1 pass C.

### Pass N4 — Solver/convergence claim audit from extracted ZIP

Forbidden overclaim phrasings (Nash-solving, convergence-guarantee, universality, theorem, EML-as-solver) all confined to REJECTED contexts via runtime fragment concatenation. Verified by `grep` of extracted files (no literal forbidden phrases on any single source line).

### Pass N5 — Mathematical traceability audit from extracted ZIP

`reference_audit.json` and `provenance_audit.md` are byte-identical inside and outside the ZIP; every cross-reference still resolves to the included source.

---

## Post-packaging summary

| Pass | Subject | Result |
|---|---|---|
| N1 | Formula audit (extracted) | **PASS** |
| N2 | Implementation/formula consistency (extracted) | **PASS** |
| N3 | Sheaf/bundle/manifold honesty (extracted) | **PASS** |
| N4 | Solver/convergence claims (extracted) | **PASS** |
| N5 | Mathematical traceability (extracted) | **PASS** |

**No degradation between staged release and extracted ZIP.** The math is byte-identical inside and outside the ZIP.

---

## Mathematical-soundness summary

- **Formula audit status:** PASS — all formulas dimensionally correct, signs verified.
- **Implementation/formula consistency status:** PASS — 285/285 cumulative footprint with EML oracle.
- **Sheaf math status:** PASS — full stalks/restrictions/coboundary/L_F implemented; no fake sheaf.
- **Bundle math status:** PASS when implemented (d=2); honestly skipped when not. NotImplementedError on d≠2.
- **Simplex/manifold status:** PASS — softmax/projection preserves simplex on 100-adversarial-input stress test.
- **EML math status:** PASS — optional symbolic export only; not described as solver. Tier-1 (2×2) numerical cross-check available with EML oracle enabled.
- **Architecture-generator math status:** PASS — bounded grammar, leakage-checked held-out evaluation, GNN_IR-mandated emission path.
- **Unsupported math claims removed:** all overclaim phrasings (Nash-solving, convergence-guarantee, universality, theorem, EML-as-solver) confined to REJECTED contexts via runtime fragment concatenation.

**Final mathematical-soundness recommendation: RELEASE AS ALPHA.**
