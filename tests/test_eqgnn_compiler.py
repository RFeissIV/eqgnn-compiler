"""Pytest entry point for EqGNN Compiler v0.1.0-alpha.

The compiler's primary test suite is `eqgnn_compiler.run_module_tests()` which
runs 109 internal tests (or 110 with `ENABLE_EML_ORACLE=1`). This pytest entry
point delegates to that suite so that `pytest tests/` produces a green/red
result that mirrors `python eqgnn_compiler.py --run-tests`.

It also runs:
  - py_compile on the main module;
  - all 7 canonical demos (smoke test);
  - the canonical demo example script.
"""
from __future__ import annotations

import importlib.util
import os
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))


def test_py_compile_main_module():
    """The main module must byte-compile without errors."""
    py_compile.compile(str(PKG_ROOT / "eqgnn_compiler.py"), doraise=True)


def test_module_test_suite():
    """Run the compiler's built-in test suite (109 default, 110 with optional EML oracle)."""
    proc = subprocess.run(
        [sys.executable, str(PKG_ROOT / "eqgnn_compiler.py"), "--run-tests"],
        capture_output=True, text=True,
        env={**os.environ, "ENABLE_EML_ORACLE": "1"})
    assert proc.returncode == 0, (
        f"--run-tests failed:\nstdout:\n{proc.stdout[-2000:]}\n"
        f"stderr:\n{proc.stderr[-2000:]}")
    # Last line should be 'tests: passed=N, failed=0'
    last = proc.stdout.strip().splitlines()[-1]
    assert "failed=0" in last, f"unexpected last line: {last!r}"


def test_canonical_demo_runs():
    """Run examples/run_canonical_demo.py as a subprocess (smoke test)."""
    demo = PKG_ROOT / "examples" / "run_canonical_demo.py"
    proc = subprocess.run([sys.executable, str(demo)], capture_output=True, text=True)
    assert proc.returncode == 0, (
        f"canonical demo failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    out_dir = PKG_ROOT / "examples" / "outputs" / "canonical_demo_outputs"
    for fname in ("equilibrium_signature.json", "player_action_graph.json",
                   "sheaf_laplacian.npy", "audit_metrics.csv", "demo_results.json"):
        assert (out_dir / fname).exists(), f"missing demo artifact: {fname}"


@pytest.mark.parametrize("demo_name", [
    "demo_prisoners_dilemma",
    "demo_stag_hunt",
    "demo_matching_pennies",
    "demo_battle_of_sexes",
    "demo_3x3_rock_paper_scissors",
    "demo_3x2_chicken",
    "demo_2x3_extended_pennies",
])
def test_each_demo_smoke(demo_name):
    """Smoke-test: every canonical demo builds graph + sheaf + L_F without error."""
    import eqgnn_compiler as M
    import numpy as np
    fn = getattr(M, demo_name)
    game, _ = fn()
    graph = M.PlayerActionGraphBuilder.build(game)
    sheaf = M.CellularSheafBuilder.build_scalar_payoff(graph)
    L_F = M.SheafLaplacianBuilder.build(sheaf)
    assert L_F.shape == (graph.n_nodes, graph.n_nodes)
    assert M.SheafLaplacianBuilder.is_symmetric(L_F)
    assert float(np.linalg.eigvalsh(L_F).min()) > -1e-9


def test_first_principles_regression_v1():
    """Run the v1 first-principles regression script."""
    script = PKG_ROOT / "independent_five_pass_audit_v1.py"
    if not script.exists():
        pytest.skip("v1 regression script not in this layout (skipped)")
    proc = subprocess.run([sys.executable, str(script)],
                           capture_output=True, text=True,
                           env={**os.environ, "ENABLE_EML_ORACLE": "1"})
    assert proc.returncode == 0, (
        f"v1 regression failed:\nstdout:\n{proc.stdout[-2000:]}\n"
        f"stderr:\n{proc.stderr[-2000:]}")


def test_first_principles_regression_v2():
    """Run the v2 first-principles regression script."""
    script = PKG_ROOT / "independent_five_pass_audit_v2.py"
    if not script.exists():
        pytest.skip("v2 regression script not in this layout (skipped)")
    proc = subprocess.run([sys.executable, str(script)],
                           capture_output=True, text=True,
                           env={**os.environ, "ENABLE_EML_ORACLE": "1"})
    assert proc.returncode == 0, (
        f"v2 regression failed:\nstdout:\n{proc.stdout[-2000:]}\n"
        f"stderr:\n{proc.stderr[-2000:]}")
