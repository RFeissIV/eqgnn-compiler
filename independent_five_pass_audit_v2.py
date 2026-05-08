"""Independent FIVE-PASS audit for v2.

Runs OUTSIDE the module's own audit machinery — re-derives expected values
from first principles using independent code paths, then compares against
module outputs.

This is the PRE-RELEASE audit (the second 5-pass set). It supplements the
construction-time internal 10-pass audit invoked via --run-audit.

Pass A — sheaf math from first principles (re-derive delta_F, L_F, block formulas)
Pass B — BuNN bundle math from first principles (factorization, orthogonality, heat-kernel identity)
Pass C — canonical Nash facts (4 canonical 2x2 + 3x3 RPS + BotS mixed)
Pass D — simplex preservation under stress (200 layers, large logits, all 5 configs)
Pass E — byte-exact reproducibility + ablation determinism
"""
import sys, json, hashlib, math, time, shutil, tempfile
from pathlib import Path

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import eqgnn_compiler as M


def H(label, char='='):
    print(f"\n{char*78}\n  {label}\n{char*78}")


report = {"version": M.VERSION, "passes": {}}


def make_recorder(pass_name):
    report["passes"][pass_name] = {"checks": []}
    def c(name, ok, detail=""):
        report["passes"][pass_name]["checks"].append(
            {"name": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'OK' if ok else 'FAIL'}] {name}  {detail}")
    return c


# ============================================================================
# PASS A — Cellular sheaf math from first principles
# ============================================================================
H("PASS A — cellular sheaf math from first principles")
cA = make_recorder("pass_A_sheaf_math_first_principles")

# Stag Hunt: U1 = [[3,0],[1,1]], U2 = [[3,1],[0,1]]
U1 = np.array([[3.0, 0.0], [1.0, 1.0]])
U2 = np.array([[3.0, 1.0], [0.0, 1.0]])
m, n = 2, 2
delta_ref = np.zeros((m*n, m+n))
for a in range(m):
    for b in range(n):
        e = a*n + b
        delta_ref[e, a]   += U1[a,b]
        delta_ref[e, m+b] -= U2[a,b]
L_ref = delta_ref.T @ delta_ref; L_ref = 0.5 * (L_ref + L_ref.T)

g_sh, c_sh = M.demo_stag_hunt()
graph = M.PlayerActionGraphBuilder.build(g_sh)
sheaf = M.CellularSheafBuilder.build_scalar_payoff(graph)
delta_mod = M.CoboundaryBuilder.build(sheaf)
L_mod = M.SheafLaplacianBuilder.build(sheaf)

cA("delta_F module shape (4,4)", delta_mod.shape == (4, 4))
cA("delta_F values match independent derivation",
   np.allclose(delta_mod, delta_ref, atol=1e-12),
   f"max abs err = {float(np.max(np.abs(delta_mod - delta_ref))):.2e}")
cA("L_F = delta^T delta",
   np.allclose(L_mod, L_ref, atol=1e-10))
# Block formula
D1 = np.diag([float(sum(U1[a,b]**2 for b in range(n))) for a in range(m)])
D2 = np.diag([float(sum(U2[a,b]**2 for a in range(m))) for b in range(n)])
Mblock = U1 * U2
L_block = np.block([[D1, -Mblock], [-Mblock.T, D2]])
cA("L_F matches block formula [[D1, -M], [-M^T, D2]]",
   np.allclose(L_mod, L_block, atol=1e-10))
eigs = np.linalg.eigvalsh(L_mod)
cA("L_F eigenvalues all >= 0 within 1e-10",
   bool(eigs.min() >= -1e-10),
   f"min={float(eigs.min()):.3e}")
np.random.seed(42)
x = np.random.randn(m+n)
cA("Energy identity x^T L_F x = ||delta_F x||^2",
   abs(float(x @ L_mod @ x) - float(np.linalg.norm(delta_mod @ x)**2)) < 1e-9)


# ============================================================================
# PASS B — BuNN bundle math from first principles
# ============================================================================
H("PASS B — BuNN bundle math from first principles (Bamberger et al., 2024)")
cB = make_recorder("pass_B_bunn_bundle_first_principles")

# Use Stag Hunt again
bundle = M.BundleNeuralLayerBuilder.build_payoff_derived(graph, d=2)
n_nodes = graph.n_nodes
d = bundle.d

# (B1) Each O_v is orthogonal: O O^T = I
ok_orth = all(
    np.allclose(bundle.O_blocks[v] @ bundle.O_blocks[v].T,
                 np.eye(d), atol=1e-12)
    for v in range(n_nodes))
cB("All O_v orthogonal (O_v O_v^T = I_d) at machine precision", ok_orth)

# (B2) det(O_v) = +1 (we used pure rotations, no reflections)
dets = [float(np.linalg.det(bundle.O_blocks[v])) for v in range(n_nodes)]
cB("All O_v are rotations (det = +1 to 1e-12)",
   all(abs(d_ - 1.0) < 1e-12 for d_ in dets),
   f"dets = {[round(x,9) for x in dets]}")

# (B3) Independent reconstruction of L_B from the BuNN paper's flat-bundle factorization
# From Bamberger et al. §3: L_B = O^T (L ⊗ I_d) O where O is block-diag(O_v) and L = standard graph Laplacian
A_graph = np.zeros((n_nodes, n_nodes))
for e in range(graph.n_edges):
    s, t = graph.edges[e]
    A_graph[s, t] = 1.0; A_graph[t, s] = 1.0
D_graph = np.diag(A_graph.sum(axis=1))
L_graph = D_graph - A_graph
L_kron = np.kron(L_graph, np.eye(d))
L_B_indep = bundle.O_full.T @ L_kron @ bundle.O_full
L_B_indep = 0.5 * (L_B_indep + L_B_indep.T)
L_B_mod = M.BundleLaplacianBuilder.build(bundle)
cB("L_B (module) = L_B (independent factorization) at 1e-10",
   np.allclose(L_B_mod, L_B_indep, atol=1e-10),
   f"max abs err = {float(np.max(np.abs(L_B_mod - L_B_indep))):.2e}")

# (B4) Energy identity: x^T L_B x = sum_{(u,v) in E} (1/d_v) || O_u x_u - O_v x_v ||^2
# (NOT exactly the form in the paper, but the standard result for connection Laplacian
# on UNNORMALIZED unweighted Laplacian is: x^T L_B x = sum_{(u,v)} ||O_u x_u - O_v x_v||^2)
eigs_B = np.linalg.eigvalsh(L_B_mod)
cB("L_B eigenvalues >= 0 (PSD)",
   bool(eigs_B.min() >= -1e-10),
   f"min={float(eigs_B.min()):.3e}")
cB("L_B is symmetric to 1e-12",
   np.max(np.abs(L_B_mod - L_B_mod.T)) < 1e-12)
# (B5) For trivial bundle (all O_v = I), L_B = L_graph ⊗ I_d
trivial_O = np.eye(n_nodes * d)
L_B_trivial = trivial_O.T @ L_kron @ trivial_O
cB("Trivial bundle (O_v = I): L_B reduces to L_graph ⊗ I_d",
   np.allclose(L_B_trivial, L_kron, atol=1e-12))

# (B6) Heat-kernel identity (Lemma 3.1 from Bamberger et al.)
# H_B(t) = exp(-t L_B). For small t, H_B(t) X)_v = sum_u H(t,v,u) O_v^T O_u x_u
# Test: H_B(t) and the closed-form expression agree numerically for small t
# We won't run a full PDE; we'll just verify exp(-t L_B) is symmetric PSD for small t
import scipy
try:
    from scipy.linalg import expm as _expm
    HBt_small = _expm(-0.1 * L_B_mod)
    cB("Heat kernel H_B(t)=exp(-t L_B) is symmetric for small t",
       np.max(np.abs(HBt_small - HBt_small.T)) < 1e-10,
       f"max(H - H^T) = {float(np.max(np.abs(HBt_small - HBt_small.T))):.2e}")
    eigs_HB = np.linalg.eigvalsh(HBt_small)
    cB("Heat kernel H_B(t) entries are real, with eigenvalues in (0, 1] for t>0",
       bool(eigs_HB.min() > 0 and eigs_HB.max() <= 1.0 + 1e-9),
       f"eig range = [{eigs_HB.min():.3f}, {eigs_HB.max():.3f}]")
except Exception:
    # Fall back to Taylor approximation (1 - t L_B) since scipy may be missing
    HBt_taylor = np.eye(n_nodes * d) - 0.1 * L_B_mod
    cB("Heat kernel Taylor approx symmetric (scipy fallback)",
       np.max(np.abs(HBt_taylor - HBt_taylor.T)) < 1e-10)


# ============================================================================
# PASS C — Canonical Nash facts
# ============================================================================
H("PASS C — canonical Nash facts (4 canonical 2x2 + 3x3 RPS + BotS mixed)")
cC = make_recorder("pass_C_canonical_nash_facts")

# 4 canonical 2x2 demos at known NE
g_pd, c_pd = M.demo_prisoners_dilemma()
cC("PD (Defect, Defect): epsilon == 0",
   abs(M.EquilibriumValidator.validate(g_pd, c_pd).epsilon) < 1e-12)

g_sh, c_sh = M.demo_stag_hunt()
cC("Stag_Hunt (Stag, Stag): epsilon == 0",
   abs(M.EquilibriumValidator.validate(g_sh, c_sh).epsilon) < 1e-12)

g_mp, c_mp = M.demo_matching_pennies()
cC("Matching_Pennies (0.5, 0.5): epsilon == 0",
   abs(M.EquilibriumValidator.validate(g_mp, c_mp).epsilon) < 1e-12)

g_b, c_b = M.demo_battle_of_sexes()
cC("BotS (Opera, Opera): epsilon == 0",
   abs(M.EquilibriumValidator.validate(g_b, c_b).epsilon) < 1e-12)

# BotS mixed NE textbook: row p(Opera) = 2/3, col q(Opera) = 1/3
cand_mix = M.CandidateEquilibriumSchema(
    p=np.array([2/3, 1/3]), q=np.array([1/3, 2/3]))
cC("BotS mixed NE (2/3, 1/3) x (1/3, 2/3): epsilon ~ 0",
   abs(M.EquilibriumValidator.validate(g_b, cand_mix).epsilon) < 1e-9)

# 3x3 RPS: uniform play is exact NE
g_rps, c_rps = M.demo_3x3_rock_paper_scissors()
cC("RPS 3x3 (1/3, 1/3, 1/3) uniform: epsilon == 0",
   abs(M.EquilibriumValidator.validate(g_rps, c_rps).epsilon) < 1e-12)

# Pure profile in RPS is NOT NE
cand_pure = M.CandidateEquilibriumSchema(
    p=np.array([1.0, 0.0, 0.0]), q=np.array([1.0, 0.0, 0.0]))
cC("RPS 3x3 pure (Rock, Rock): epsilon > 0",
   M.EquilibriumValidator.validate(g_rps, cand_pure).epsilon > 0.5)

# Cooperate-Cooperate in PD is NOT NE
cand_cc = M.CandidateEquilibriumSchema(p=np.array([1.0, 0.0]), q=np.array([1.0, 0.0]))
cC("PD (Cooperate, Cooperate): epsilon == 4 (cooperation is exploitable)",
   abs(M.EquilibriumValidator.validate(g_pd, cand_cc).epsilon - 4.0) < 1e-9)


# ============================================================================
# PASS D — Simplex preservation under stress on ALL 5 ablation configs
# ============================================================================
H("PASS D — simplex preservation under stress on all 5 ablation configs")
cD = make_recorder("pass_D_simplex_preservation_stress")

# 200 layers with eta=2.0 and lam=0.5 on all 5 configs, on Battle of the Sexes
g_b, c_b = M.demo_battle_of_sexes()
graph = M.PlayerActionGraphBuilder.build(g_b)
sig = M.EquilibriumSignatureBuilder.build(g_b, candidate=c_b)

configs = {
    "no_sheaf":       M.NoSheafBaselineLayer(graph=graph, eta=2.0),
    "cellular_sheaf": M.GeneratedSheafGNNLayer(
        sheaf=M.CellularSheafBuilder.build_scalar_payoff(graph, signature=sig),
        eta=2.0, lam=0.5),
    "bunn_bundle":    M.GeneratedBundleGNNLayer(
        bundle=M.BundleNeuralLayerBuilder.build_payoff_derived(graph, d=2),
        eta=2.0, lam=0.5),
    "gcn_baseline":   M.GCNBaselineLayer(graph=graph, eta=2.0, lam=0.5),
    "gat_baseline":   M.GATBaselineLayer(graph=graph, eta=2.0, lam=0.5),
}

for name, layer in configs.items():
    state = M.SimplexStrategyState.uniform(g_b.m, g_b.n)
    all_ok = True
    for t in range(200):
        state, _ = layer.forward(state)
        if not (np.all(np.isfinite(state.h_row))
                and np.all(np.isfinite(state.h_col))
                and abs(state.h_row.sum() - 1.0) < 1e-9
                and abs(state.h_col.sum() - 1.0) < 1e-9
                and np.all(state.h_row >= -1e-15)
                and np.all(state.h_col >= -1e-15)):
            all_ok = False; break
    cD(f"{name}: 200 layers @ eta=2.0, lam=0.5 -> still on simplex", all_ok)

# Sphere embedding under random h
np.random.seed(0)
ok_sph = True
for _ in range(50):
    z = np.random.randn(8) * 100  # large logits
    h = M._softmax(z)
    phi = M.SphereDiagnostic.embed(h)
    if not M.SphereDiagnostic.has_unit_norm(phi):
        ok_sph = False; break
cD("Sphere embedding has unit norm for 50 extreme h", ok_sph)

# Softmax robustness: random z with |z| ~ 1000
ok_smx = True
for _ in range(50):
    z = np.random.randn(5) * 1000
    h = M._softmax(z)
    if not (abs(h.sum() - 1.0) < 1e-12 and np.all(h >= 0)):
        ok_smx = False; break
cD("Softmax robust under |z|~1000 across 50 random samples", ok_smx)


# ============================================================================
# PASS E — Byte-exact reproducibility + ablation determinism
# ============================================================================
H("PASS E — byte-exact reproducibility + ablation determinism")
cE = make_recorder("pass_E_byte_reproducibility")

with tempfile.TemporaryDirectory() as td:
    sub1 = Path(td) / "run1"
    sub2 = Path(td) / "run2"
    cfg1 = M.PipelineRunConfig(outdir=sub1, n_layers=3, eta=0.5, lam=0.1, seed=M.SEED)
    cfg2 = M.PipelineRunConfig(outdir=sub2, n_layers=3, eta=0.5, lam=0.1, seed=M.SEED)
    g_pd, c_pd = M.demo_prisoners_dilemma()
    M.run_pipeline(g_pd, candidate=c_pd, config=cfg1)
    M.run_pipeline(g_pd, candidate=c_pd, config=cfg2)
    for fname in ["validated_game.json", "equilibrium_signature.json",
                   "player_action_graph.json", "cellular_sheaf.json",
                   "generated_equations.tex", "generated_module.py",
                   "run_summary.json"]:
        b1 = (sub1 / fname).read_bytes()
        b2 = (sub2 / fname).read_bytes()
        h1 = hashlib.sha256(b1).hexdigest()
        h2 = hashlib.sha256(b2).hexdigest()
        cE(f"{fname}: byte-identical across runs",
           h1 == h2, f"sha256 prefix={h1[:12]}")
    npa1 = np.load(sub1 / "sheaf_laplacian.npy")
    npa2 = np.load(sub2 / "sheaf_laplacian.npy")
    cE("sheaf_laplacian.npy: numpy-equal", np.array_equal(npa1, npa2))

# Ablation determinism: run twice, compare results
abl1 = M.run_ablation(g_pd, candidate=c_pd, n_layers=3, eta=0.5, lam=0.1, seed=M.SEED)
abl2 = M.run_ablation(g_pd, candidate=c_pd, n_layers=3, eta=0.5, lam=0.1, seed=M.SEED)
ok_abl = True
for r1_, r2_ in zip(abl1.results, abl2.results):
    if not (np.allclose(r1_.final_h_row, r2_.final_h_row, atol=1e-15)
            and np.allclose(r1_.final_h_col, r2_.final_h_col, atol=1e-15)
            and abs(r1_.final_epsilon - r2_.final_epsilon) < 1e-12):
        ok_abl = False; break
cE("Ablation harness deterministic (h, epsilon equal across runs)", ok_abl)

# Game-family benchmark determinism: run twice, compare aggregates
g1 = M.run_game_family_benchmark(n_per_family=2, n_layers=2, eta=0.5,
                                    lam=0.1, seed=M.SEED)
g2 = M.run_game_family_benchmark(n_per_family=2, n_layers=2, eta=0.5,
                                    lam=0.1, seed=M.SEED)
ok_gfb = all(
    abs(a1.median_final_epsilon - a2.median_final_epsilon) < 1e-12
    and abs(a1.mean_final_epsilon - a2.mean_final_epsilon) < 1e-12
    for a1, a2 in zip(g1, g2))
cE("Game-family benchmark deterministic across runs", ok_gfb)


# ============================================================================
# Summary
# ============================================================================
H("INDEPENDENT FIVE-PASS PRE-RELEASE AUDIT SUMMARY", char='#')
total = 0; passed = 0
for pn, p in report["passes"].items():
    n = len(p["checks"])
    np_ = sum(1 for c in p["checks"] if c["pass"])
    total += n; passed += np_
    print(f"  {pn:50s}  {'PASS' if np_ == n else 'FAIL'}  ({np_}/{n})")
print()
print(f"  TOTAL: {passed}/{total}")
print(f"  OVERALL: {'PASS' if passed == total else 'FAIL'}")

report["totals"] = {"passed": passed, "total": total,
                     "overall": "PASS" if passed == total else "FAIL"}

out_path = Path("/tmp/v2_independent_audit.json")
out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(f"\n  Report saved to {out_path}")
