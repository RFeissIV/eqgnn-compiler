# Examples — EqGNN Compiler v0.1.0-alpha

This directory contains canonical demos. Each demo is small, deterministic, and writes its outputs into `outputs/`.

## `run_canonical_demo.py`

Builds the **Prisoner's Dilemma** 2 × 2 game, validates the (D, D) candidate as an exact NE, constructs the player-action graph, builds the cellular-sheaf Laplacian L_F, runs a 2-layer simplex-preserving update with sheaf regularization, and writes a small set of audit artifacts to `outputs/canonical_demo_outputs/`.

Run from the package root:

```bash
python examples/run_canonical_demo.py
```

Generated outputs:

- `outputs/canonical_demo_outputs/equilibrium_signature.json` — sigma_row, sigma_col, approx-NE ε.
- `outputs/canonical_demo_outputs/player_action_graph.json` — n_nodes, n_edges, edge features.
- `outputs/canonical_demo_outputs/sheaf_laplacian.npy` — L_F = δ_F^T δ_F as a numpy array.
- `outputs/canonical_demo_outputs/audit_metrics.csv` — diagnostic metrics with provenance-friendly column names.
- `outputs/canonical_demo_outputs/demo_results.json` — summary including the per-demo claim boundary.

The demo is deterministic; running it twice should produce byte-identical JSON outputs (the `.npy` may differ in metadata but identical in array bytes).

## Other built-in demos

The compiler ships seven canonical demo games:

| Game | Shape | Function |
|---|---|---|
| Prisoner's Dilemma | 2 × 2 | `eqgnn_compiler.demo_prisoners_dilemma` |
| Stag Hunt | 2 × 2 | `eqgnn_compiler.demo_stag_hunt` |
| Matching Pennies | 2 × 2 | `eqgnn_compiler.demo_matching_pennies` |
| Battle of the Sexes | 2 × 2 | `eqgnn_compiler.demo_battle_of_sexes` |
| Rock–Paper–Scissors | 3 × 3 | `eqgnn_compiler.demo_3x3_rock_paper_scissors` |
| Chicken | 3 × 2 | `eqgnn_compiler.demo_3x2_chicken` |
| Extended Pennies | 2 × 3 | `eqgnn_compiler.demo_2x3_extended_pennies` |

To run all seven demos with the full pipeline (each emitting a complete artifact set), use the CLI:

```bash
python eqgnn_compiler.py --run-demos --outdir _demos_2x2
python eqgnn_compiler.py --run-mxn-demos --outdir _demos_mxn
```

## Claim boundary

Examples in this directory are **diagnostic demonstrations**, not proofs of Nash convergence. They illustrate that:

- the cellular-sheaf Laplacian L_F is symmetric and positive semidefinite up to floating-point tolerance;
- the simplex-preserving update keeps strategies on the simplex;
- the exploitability metric ε reports a small (often zero) value at known exact NE.

They do not demonstrate that the update rule converges to a Nash equilibrium for an arbitrary input game.
