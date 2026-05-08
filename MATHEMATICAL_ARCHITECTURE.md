# Mathematical Architecture — EqGNN Compiler v0.1.0-alpha

This document describes only the architecture currently implemented in this release. Each section corresponds to a concrete module / dataclass / function in `eqgnn_compiler.py`.

## Pipeline

```
finite game / optional candidate equilibrium
    ↓                                  GameInputSchema, CandidateEquilibriumSchema
equilibrium validation
    ↓                                  EquilibriumValidator
equilibrium signature
    ↓                                  EquilibriumSignatureBuilder
player-action graph
    ↓                                  PlayerActionGraphBuilder
cellular sheaf
    ↓                                  CellularSheafBuilder
       node stalks F_v ∈ R, edge stalks F_e ∈ R^2
       restriction maps F_{v ◁ e}
       coboundary δ_F : C^0(F) → C^1(F)
       sheaf Laplacian L_F = δ_F^T δ_F
       compatibility operator
simplex-preserving strategy update
    ↓                                  SimplexStrategyState (softmax / projection)
generated message/update GNN rule
    ↓                                  GeneratedSheafGNNLayer
audit metrics
                                       AuditReportWriter
optional artifacts (off by default; opt-in)
    bundle-neural-layer (experimental, arXiv preprint provenance)
    architecture generator + GNN_IR translation layer (experimental)
    EML normal-form export (experimental, gated by ENABLE_EML_ORACLE=1)
```

## 1. Finite normal-form game

A 2-player finite normal-form game is the tuple

  Γ = (N, {A_i}_{i ∈ N}, {u_i}_{i ∈ N})

where N = {1, 2}, A_1 = {a_1, …, a_m} is the row player's action set, A_2 = {b_1, …, b_n} is the column player's action set, and the payoff matrices are U_1 ∈ R^{m × n} and U_2 ∈ R^{m × n} indexed so that u_1(a, b) = (U_1)_{a, b} and u_2(a, b) = (U_2)_{a, b}.

In code: `GameInputSchema(name, family, n_players=2, actions=((...,...),(...,...)), U1, U2)`. The schema's `__post_init__` enforces 2-player only (raises `NotImplementedError` for n_players ≠ 2), enforces matching shapes, and enforces that `len(actions[i]) == U_i.shape[i]`.

## 2. Mixed-strategy simplex

A mixed strategy for player i is a probability distribution σ_i over A_i:

  σ_i ∈ Δ(A_i) = { x ∈ R^{|A_i|}_{≥ 0} : Σ_a x_a = 1 }.

In code: `SimplexStrategyState(z_row, z_col)` carries logits; `from_probs(p, q)` projects probabilities onto the log-domain via `log(clip(p, ε, ∞))`. Applying `_softmax` recovers the simplex point.

## 3. Expected payoff

For 2-player games, expected payoffs under (p, q) ∈ Δ(A_1) × Δ(A_2) are

  J_1(p, q) = pᵀ U_1 q,
  J_2(p, q) = pᵀ U_2 q.

In code: `EquilibriumValidator.validate(game, candidate).welfare = J_1 + J_2`. Tests verify J_1 = pᵀ U_1 q at the 2 × 2 NE for Prisoner's Dilemma, Matching Pennies, Battle of the Sexes.

## 4. Unilateral deviation gains and approximate exploitability

For a candidate (p, q):

  ε_1(p, q) = max_a (U_1 q)_a − pᵀ U_1 q,
  ε_2(p, q) = max_b (U_2ᵀ p)_b − pᵀ U_2 q,
  ε(p, q)  = max(0, ε_1) + max(0, ε_2).

The validator reports (p, q) as an approximate equilibrium of tolerance τ iff ε(p, q) ≤ τ. The default τ is 1e-9. ε(p, q) is **not** described or reported as a proof of Nash convergence; it is an exploitability metric.

In code: `EquilibriumValidator.validate` and `_v3_run_candidate` both compute these formulas. Tests assert ε ≈ 0 at known exact NE for the four 2 × 2 demos.

## 5. CCE-style gap

For the same (p, q):

  CCEgap(p, q) = max(0, max_a (U_1 q)_a − J_1) + max(0, max_b (U_2ᵀ p)_b − J_2).

In code: `_v3_run_candidate` computes `cce_gap`. CCEgap is reported alongside ε for diagnostic comparison.

## 6. Player-action graph

For Γ define

  V = { v_{i, a} : i ∈ N, a ∈ A_i },
  E = { (v_{1, a}, v_{2, b}) : a ∈ A_1, b ∈ A_2 },
  e_{ab} = (U_1(a, b), U_2(a, b))                  edge feature.

Each node belongs to exactly one player. There are |A_1| + |A_2| nodes, and |A_1| × |A_2| edges (the bipartite player-action graph). For 2 × 2 games, |V| = 4 and |E| = 4.

In code: `PlayerActionGraphBuilder.build(game)` returns `PlayerActionGraph(n_nodes, n_edges, node_player, node_action, edges, edge_features, edge_action_pair)`. The 2 × 2 graph is illustrated in audit pass 2 of the test suite.

## 7. Cellular sheaf objects

A cellular sheaf F on the player-action graph has:

- node stalk F_{v_{i, a}} ≅ R (a scalar value at each player-action node);
- edge stalk F_{e_{a, b}} ≅ R^2 (two scalar values at each edge: one per player's perspective);
- restriction maps F_{v ◁ e} : F_v → F_e indexing the player's component of the edge stalk;
- coboundary δ_F : C^0(F) → C^1(F) defined edgewise as

    δ_F(x)_{e_{a, b}} = (U_1(a, b) x_{v_{1, a}} − U_2(a, b) x_{v_{2, b}})

  in the case of the scalar payoff sheaf shipped with this release;
- sheaf Laplacian L_F = δ_F^T δ_F, an n × n symmetric positive semidefinite matrix where n = |V|.

In code:

- `CellularSheafBuilder.build_scalar_payoff(graph)` builds F.
- `RestrictionMapBuilder.build(sheaf)` writes the restriction maps as a `(n_edges, n_nodes)` selector / scaling matrix.
- `CoboundaryBuilder.build(sheaf)` constructs δ_F as a `(n_edges, n_nodes)` matrix (one row per edge, with two non-zero columns for the two endpoints).
- `SheafLaplacianBuilder.build(sheaf)` returns L_F = δ_F^T δ_F and provides `is_symmetric` and `is_psd_within(tol)` helpers.

The first-principles regression `independent_five_pass_audit_v1.py` rebuilds δ_F from scratch and verifies `np.allclose(L_F, δ_F^T δ_F)` at machine precision on all 7 demos. It also asserts symmetry and PSD-ness with `min eig ≥ −10⁻⁹`.

This codebase does not call ordinary adjacency message passing a sheaf. Test 70 + audit pass 16 verify that the `cellular_sheaf_L_F` provenance label is `peer_reviewed_source` (Bodnar et al., NeurIPS 2022). Test for "fake sheaf rejection" at audit pass 16 (rule 9) confirms that `message_type='sheaf_inconsistency_message'` combined with `compatibility_operator='none'` is rejected (`valid=False`) by the `GNN_IR` audit checks.

## 8. Simplex-preserving update

Each layer applies an advantage-softmax update of the form

  z_i^{(t+1)} = z_i^{(t)} + η · (U_i h_{−i} − h_i^T (U_i h_{−i}) · 1) − λ · Π_i (L_F h),
  h_i^{(t+1)} = softmax(z_i^{(t+1)}),

where h_i = softmax(z_i), Π_i restricts L_F h to the i-th player's node block, η is the step size, and λ is the sheaf-regularization strength.

Audit pass 4 + test 47 verify `|sum(h_i) − 1| < 10⁻¹²` and `min(h_i) ≥ 0` after every update on all 7 demos. The 100-adversarial-input simplex stress test (independent regression v1 pass C) verifies the same on random extreme inputs.

## 9. Audit metrics

For each (game, candidate, spec, seed) the runner reports:

- `final_eps`            — exploitability after the layer chain.
- `cce_gap`              — CCE-style gap.
- `entropy`              — strategy entropy.
- `stability`            — mean displacement over the last K = min(2, depth) steps.
- `d_eq`                 — distance from final h to the candidate equilibrium (joint sphere distance) when known.
- `simplex_violation`    — `|sum h − 1| + max(0, −min h)` for both players.
- `finite_output_pass`   — true iff every reported metric is finite.
- `runtime`              — wall-clock seconds.

These metrics are diagnostic indicators of equilibrium-relevant behavior. None of them is described as a proof of Nash convergence.

## 10. Optional bundle-neural-layer (experimental)

When the architecture spec requests `compatibility_operator='bunn_transport_LB'`, a flat vector bundle of dimension d = 2 is built with payoff-derived orthogonal block transports O_v ∈ O(2). The bundle Laplacian factors as

  L_B = O^T (L_graph ⊗ I_d) O,

where L_graph is the standard graph Laplacian of the player-action graph and O is block-diagonal with blocks O_v. The first-principles regression v2 pass B verifies this factorization at machine precision on the Stag Hunt demo, plus orthogonality of every O_v.

This release supports d = 2 only; `BundleNeuralLayerBuilder.build_payoff_derived(graph, d=2)` raises `NotImplementedError` for d ≠ 2.

The provenance category for the bundle layer is `arxiv_preprint` (after Bamberger et al., 2024 preprint), not `peer_reviewed_source`. The bundle layer is **experimental** and is offered as a geometric ablation alternative to the cellular sheaf, not as a verified reproduction of the upstream BuNN PyTorch reference.

## 11. Optional architecture generator + GNN_IR translation layer (experimental)

When `--generate-architectures` is passed, the runner samples candidate `ArchitectureSpec`s from a bounded grammar (12 fields × small choice sets, three search strategies: `grid_small`, `random`, `evolutionary`). Each candidate is **mandatorily** translated into a typed `GNN_IR` before any code is emitted. `GNN_IR` has 13 required fields:

1. `architecture_hash` — deterministic 16-hex-char hash of the spec.
2. `node_state_definition` — kind + augmentation description.
3. `message_function` — symbolic + LaTeX form, signature, source.
4. `aggregation_function` — symbolic + LaTeX form, kind.
5. `update_function` — symbolic + LaTeX form, kind.
6. `strategy_map` — geometry + LaTeX.
7. `readout` — symbolic + LaTeX.
8. `compatibility_operator` — symbol + LaTeX + source.
9. `required_inputs` — list of required input keys.
10. `parameter_spec` — depth, hidden_dim, lambda_sheaf, etc.
11. `equations_latex` — multi-line LaTeX block.
12. `generated_code_plan` — list of plan steps.
13. `audit_checks` — 15 IR-level checks (rules 1–15) including the **fake-sheaf rejection** rule 9 (`sheaf_inconsistency_message + compatibility_operator='none'` ⇒ `valid=False`).
14. `provenance_labels` — list of (component, citation, category, source_ref) tuples drawn from the 5-category frozen registry.

`emit_v3_artifacts(spec, game, dir)` performs `spec → GNN_IR → equations.tex → code_plan.json → module.py → runtime verification`. If any audit check fails, no module is written; the IR's `valid=False` and `skip_reason` are recorded.

Architecture generation is experimental, bounded, empirical, and optional. The selected architecture is the **best observed candidate** under the specified scoring rule, candidate set, and random seed. It is not a universally optimal architecture.

## 12. Optional EML normal-form export (experimental)

When `ENABLE_EML_ORACLE=1` is set in the environment, the optional EML compiler module `eml_oracle.py` is imported and a structural expression-tree dump of the generated message/update rule is produced. For 2 × 2 games, an oracle cross-check `evaluate_normal_form_on_payoffs` returns numerical errors `E_1_max_err, E_2_max_err < 10⁻⁶` for supported primitives. EML primitives are labeled honestly:

- `exact` — closed-form arithmetic (mul, add, sub).
- `numerical_guard` — log/exp/div with explicit clipping.
- `composite_named` — softmax expansion documented in `EML_PRIMITIVE_EXPANSIONS`.
- `surrogate` — smooth approximations of non-smooth ops (e.g., `max`).
- `unsupported` — explicitly rejected.

EML is **optional symbolic export / audit infrastructure only**. It is **not** a solver, **not** an optimizer, and **not** a convergence proof. The EML preprint provenance is `arxiv_preprint`; the companion module's provenance is `uploaded_project_artifact`.

## What is not implemented in this release

- n-player games (n > 2). `GameInputSchema.__post_init__` raises `NotImplementedError`.
- bundle dimension d > 2. `BundleNeuralLayerBuilder.build_payoff_derived` raises `NotImplementedError`.
- A formal proof that any of the implemented update rules converges to a Nash equilibrium.
- A formal proof that any of the implemented update rules is universally optimal.
- A claim that EML symbolic export validates the GNN's solution behavior.
- A claim that the bundle layer is a verified reproduction of any upstream reference.
