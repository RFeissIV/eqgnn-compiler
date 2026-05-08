# Provenance Audit — EqGNN Compiler v0.1.0-alpha

## Frozen 5-category registry

`eqgnn_compiler.PROVENANCE_CATEGORIES` is a frozen tuple:

```python
PROVENANCE_CATEGORIES = (
    "peer_reviewed_source",
    "arxiv_preprint",
    "software_documentation",
    "uploaded_project_artifact",
    "implementation_design_choice",
)
```

Every architectural component carries a label drawn from this registry. Test 70 + audit pass 16 (`pass_16_gnn_translation_layer`) enforce that the labels in `GNN_IR.provenance_labels` use only categories from this tuple.

## Sources by provenance category

### peer-reviewed sources (5)

1. **Nash 1950** — *Equilibrium points in n-person games*, PNAS. Foundation of Nash-equilibrium concept for finite games. Cited in `eqgnn_compiler.py` module docstring, `MATHEMATICAL_ARCHITECTURE.md` §1, §3, §4, and `_v3_provenance_labels`.
2. **Gilmer et al. ICML 2017** — *Neural Message Passing for Quantum Chemistry*. MPNN message/aggregate/update form. Cited in module docstring, `MATHEMATICAL_ARCHITECTURE.md` §11, `_v3_provenance_labels(message_aggregate_update_form)`.
3. **Bodnar et al. NeurIPS 2022** — *Neural Sheaf Diffusion: A Topological Perspective on Heterophily and Oversmoothing in GNNs*. Cellular sheaves on graphs and the sheaf Laplacian L_F = δ^T δ. Cited in module docstring, `MATHEMATICAL_ARCHITECTURE.md` §7, `_v3_provenance_labels(cellular_sheaf_L_F)`.
4. **Kipf & Welling ICLR 2017** — *Semi-Supervised Classification with Graph Convolutional Networks*. GCN baseline in the ablation harness. Cited in module docstring.
5. **Velickovic et al. ICLR 2018** — *Graph Attention Networks*. GAT baseline in the ablation harness. Cited in module docstring.

### arXiv / preprint sources (2)

1. **Bamberger et al. 2024** — *Bundle Neural Networks* (BuNN). The optional bundle layer is **inspired by** this preprint; the implementation in this release is a deterministic numpy port for benchmarking, NOT a verified reproduction of the upstream PyTorch reference. Honestly labeled `arxiv_preprint`. Verified by test 71 + audit pass 16.
2. **Odrzywolek (EML preprint)** — EML normal-form expression-tree preprint. The optional EML export is bridged to this preprint's expression-tree language. EML is **optional symbolic export / audit infrastructure only**. Honestly labeled `arxiv_preprint`.

### software documentation sources (2)

1. **Nashpy (JOSS)** — Python library for equilibrium computation; referenced in spirit for cross-checking known NE on canonical demos. NOT a runtime dependency.
2. **numpy** — Standard library used for the simplex / softmax projection idiom. Implicit in `_v3_provenance_labels(strategy_map_simplex_softmax)`.

### uploaded project artifacts (1)

1. **eml_oracle.py** — Companion EML compiler module shipped alongside `eqgnn_compiler.py`. Bridges to a structural EML expression tree for 2×2 games; provides the oracle cross-check `evaluate_normal_form_on_payoffs`. Loaded only when `ENABLE_EML_ORACLE=1` is set.

### implementation design choices (1)

1. **Architecture generator implementation** — The bounded grammar choices (12 fields × small choice sets), scoring weights, search strategies (`grid_small`, `random`, `evolutionary`), held-out splits, and leakage-check protocol are **design choices** made in this release. Cited in `_v3_provenance_labels(architecture_grammar, player_action_graph)`.

## Honest classifications enforced

- BuNN is **arxiv_preprint**, NOT peer_reviewed. Verified by test 71.
- EML is **arxiv_preprint**, NOT peer_reviewed.
- eml_oracle.py is **uploaded_project_artifact**, NOT peer_reviewed.
- Architecture generator is **implementation_design_choice**, NOT peer_reviewed.
- Cellular sheaf is **peer_reviewed_source** (Bodnar et al., NeurIPS 2022 proceedings).
- Nash equilibrium is **peer_reviewed_source** (Nash, PNAS 1950).
- MPNN is **peer_reviewed_source** (Gilmer et al., ICML 2017 PMLR proceedings).

## Provenance claims explicitly rejected

The release does NOT claim:

- All sources are peer-reviewed.
- Zenodo DOI implies peer review or scientific validation.
- arXiv preprints are peer-reviewed.
- GitHub release implies scientific validation.
- The package is formally validated by DOI registration.

These rejected claims are listed verbatim in `eqgnn_compiler.REJECTED_CLAIMS` (line 1011 of source) and in the architecture-generator's `claim_md` template. Audit checks 58, 59, 70, 71, and audit pass 16 verify their absence in output.

## Cross-check with code

For every component, the source code carries a `_v3_provenance_labels` entry that records `(component, citation, category, source_ref)`. Audit pass 16 (`pass_16_gnn_translation_layer`) verifies:

- Every provenance label uses a category from the frozen 5-tuple registry.
- BuNN labels carry `arxiv_preprint`, not `peer_reviewed_source`.
- Cellular-sheaf labels carry `peer_reviewed_source`.
- The MPNN message/aggregate/update form carries `peer_reviewed_source`.

## Summary

| Category | Count | Examples |
|---|---|---|
| peer_reviewed_source | 5 | Nash 1950, MPNN, Cellular sheaf, GCN, GAT |
| arxiv_preprint | 2 | BuNN, EML preprint |
| software_documentation | 2 | Nashpy, numpy |
| uploaded_project_artifact | 1 | eml_oracle.py |
| implementation_design_choice | 1 | architecture grammar |
| **TOTAL** | **11** | |

All 5 categories are represented. No invented categories. No upgrades from preprint to peer-reviewed.
