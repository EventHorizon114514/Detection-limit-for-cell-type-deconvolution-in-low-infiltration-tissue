"""floorDecon — detection-limit criteria, reference-side violation injection and a reporting
checklist for bulk cell-type deconvolution (v0.3.0).

Public API
----------
criteria : null_threshold / pstar / fit_b / ceiling_to_grid / sustained_floor /
           evaluate_gradient
checklist: ITEMS / score_report / compliance_index / audit
inflation: inflation_summarize / inflation_table
align    : infer_id_kind / decode_var_group / read_h5ad_var /
           build_symbol_ensembl_map / to_ensembl / common_genes / map_labels
inject   : ambient_contamination / cell_size_equalize / length_bias /
           annotation_column_mix / gene_dropout / replace_columns / blend_genes /
           diagnose / LADDER

Hard rules
----------
1. Units: se0 and est share one unit (usually a fraction); p* is returned as a percentage.
2. A grid floor and the continuous p* are different scales; never compare their magnitudes.
3. Degeneracy must be explicit: b <= 0, SE0 == 0, n0 < 2 -- never silently dropped.
4. Cross-dataset alignment infers the identifier kind first; an empty intersection raises.
5. An injection must be provable via ``diagnose``, otherwise a null result is uninterpretable.
"""
__version__ = "0.3.0"

from .align import (build_symbol_ensembl_map, common_genes, decode_var_group,
                    infer_id_kind, map_labels, read_h5ad_var, to_ensembl)
from .checklist import ITEMS, audit, compliance_index, score_report
from .criteria import (ALPHA_DEFAULT, GRID_DEFAULT, ceiling_to_grid,
                       evaluate_gradient, fit_b, null_threshold, pstar,
                       sustained_floor)
from .inflation import summarize as inflation_summarize
from .inflation import table as inflation_table
from .inject import (LADDER, ambient_contamination, annotation_column_mix,
                     blend_genes, cell_size_equalize, diagnose, gene_dropout,
                     length_bias, replace_columns)

__all__ = [
    "GRID_DEFAULT", "ALPHA_DEFAULT", "null_threshold", "pstar", "fit_b",
    "ceiling_to_grid", "sustained_floor", "evaluate_gradient",
    "ITEMS", "score_report", "compliance_index", "audit",
    "inflation_summarize", "inflation_table",
    "infer_id_kind", "decode_var_group", "read_h5ad_var",
    "build_symbol_ensembl_map", "to_ensembl", "common_genes", "map_labels",
    "ambient_contamination", "cell_size_equalize", "length_bias",
    "annotation_column_mix", "gene_dropout", "replace_columns", "blend_genes",
    "diagnose", "LADDER", "__version__",
]

from .probability import rank_cutoff, sustained_probability_boundary, few_point_boundary, evaluate_detection
__all__ += ["rank_cutoff", "sustained_probability_boundary", "few_point_boundary", "evaluate_detection"]
