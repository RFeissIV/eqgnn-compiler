#!/usr/bin/env python3
"""Canonical demo for EqGNN Compiler v0.1.0-alpha.

Builds the Prisoner's Dilemma 2x2 game, validates the (D, D) candidate as an
exact NE, constructs the player-action graph, builds the cellular-sheaf
Laplacian L_F, runs a 2-layer simplex-preserving update, and writes a small
set of audit artifacts to ./examples/outputs/canonical_demo_outputs/.

Run from the package root:

    python examples/run_canonical_demo.py

Outputs:
    examples/outputs/canonical_demo_outputs/
        equilibrium_signature.json
        player_action_graph.json
        sheaf_laplacian.npy
        audit_metrics.csv
        demo_results.json
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

# Make the package source importable when running from any directory.
HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent
sys.path.insert(0, str(PKG_ROOT))

import eqgnn_compiler as M


def _is_simplex(h, atol=1e-12):
    """h sums to 1, all entries nonnegative."""
    return abs(float(np.asarray(h).sum()) - 1.0) <= atol and float(np.asarray(h).min()) >= -atol


def main() -> int:
    outdir = HERE / "outputs" / "canonical_demo_outputs"
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. Build Prisoner's Dilemma + (D, D) candidate.
    game, candidate = M.demo_prisoners_dilemma()

    # 2. Validate the candidate.
    rep = M.EquilibriumValidator.validate(game, candidate)
    print(f"Game:        {game.name}  ({game.U1.shape[0]}x{game.U1.shape[1]})")
    print(f"Candidate:   p={candidate.p.tolist()},  q={candidate.q.tolist()},  source={candidate.source!r}")
    print(f"Welfare:     J = J1 + J2 = {rep.welfare:.4f}")
    print(f"epsilon:     eps = {rep.epsilon:.2e}  (approximate-NE iff eps <= tau)")
    print(f"approx_NE:   {bool(rep.epsilon <= 1e-9)}  (eps <= 1e-9)")

    # 3. Build the equilibrium signature, player-action graph, sheaf, L_F.
    sig = M.EquilibriumSignatureBuilder.build(game, candidate=candidate)
    graph = M.PlayerActionGraphBuilder.build(game)
    sheaf = M.CellularSheafBuilder.build_scalar_payoff(graph)
    L_F = M.SheafLaplacianBuilder.build(sheaf)

    print(f"Graph:       n_nodes={graph.n_nodes}, n_edges={graph.n_edges}")
    print(f"L_F shape:   {L_F.shape},  symmetric={M.SheafLaplacianBuilder.is_symmetric(L_F)},"
           f"  PSD min_eig={float(np.linalg.eigvalsh(L_F).min()):+.2e}")

    # 4. Run a 2-layer simplex-preserving update with sheaf regularization.
    state = M.SimplexStrategyState.from_probs(sig.sigma_row, sig.sigma_col)
    layer = M.GeneratedSheafGNNLayer(sheaf=sheaf, eta=0.5, lam=0.1)
    state, _ = layer.forward(state)
    state, _ = layer.forward(state)

    final_h_row = M._softmax(state.z_row)
    final_h_col = M._softmax(state.z_col)
    final_cand = M.CandidateEquilibriumSchema(p=final_h_row, q=final_h_col, source="canonical_demo")
    rep_final = M.EquilibriumValidator.validate(game, final_cand)

    print(f"After 2 layers:")
    print(f"  h_row = {final_h_row.tolist()}")
    print(f"  h_col = {final_h_col.tolist()}")
    print(f"  eps   = {rep_final.epsilon:.2e}")
    print(f"  simplex valid = {bool(_is_simplex(final_h_row))} "
           f"+ {bool(_is_simplex(final_h_col))}")

    # 5. Write audit artifacts.
    eq_sig_json = {
        "name": sig.game.name,
        "family": sig.game.family,
        "sigma_row": sig.sigma_row.tolist(),
        "sigma_col": sig.sigma_col.tolist(),
        "approx_eps": rep.epsilon,
    }
    (outdir / "equilibrium_signature.json").write_text(
        json.dumps(eq_sig_json, indent=2), encoding="utf-8")

    pag_json = {
        "n_nodes": int(graph.n_nodes),
        "n_edges": int(graph.n_edges),
        "node_player": [int(x) for x in graph.node_player.tolist()],
        "node_action": [int(x) for x in graph.node_action.tolist()],
        "edges": [[int(s), int(t)] for s, t in graph.edges],
        "edge_features": [[float(x) for x in row] for row in graph.edge_features.tolist()],
    }
    (outdir / "player_action_graph.json").write_text(
        json.dumps(pag_json, indent=2), encoding="utf-8")

    np.save(outdir / "sheaf_laplacian.npy", L_F)

    metrics = [
        ("welfare_initial",    f"{rep.welfare:.6f}"),
        ("epsilon_initial",    f"{rep.epsilon:.6e}"),
        ("epsilon_final",      f"{rep_final.epsilon:.6e}"),
        ("L_F_symmetric",      str(bool(M.SheafLaplacianBuilder.is_symmetric(L_F)))),
        ("L_F_min_eig",        f"{float(np.linalg.eigvalsh(L_F).min()):+.6e}"),
        ("simplex_valid_row",  str(bool(_is_simplex(final_h_row)))),
        ("simplex_valid_col",  str(bool(_is_simplex(final_h_col)))),
    ]
    with open(outdir / "audit_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in metrics:
            w.writerow([k, v])

    demo_results = {
        "release": "EqGNN Compiler v0.1.0-alpha",
        "doi": "10.5281/zenodo.20077010",
        "demo": "Prisoners_Dilemma 2x2",
        "epsilon_initial": rep.epsilon,
        "epsilon_final": rep_final.epsilon,
        "h_row_final": final_h_row.tolist(),
        "h_col_final": final_h_col.tolist(),
        "simplex_valid_row": bool(_is_simplex(final_h_row)),
        "simplex_valid_col": bool(_is_simplex(final_h_col)),
        "claim_boundary": (
            "This demo does not prove that GNNs solve Nash equilibria. It "
            "validates a known NE with an exploitability metric and runs a "
            "simplex-preserving update with cellular-sheaf regularization."
        ),
    }
    (outdir / "demo_results.json").write_text(
        json.dumps(demo_results, indent=2), encoding="utf-8")

    print(f"\nWrote demo outputs to: {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
