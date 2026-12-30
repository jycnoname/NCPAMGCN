# NCPAMGCN

Predicting PTM site–disease associations using a three-graph GCN with Transformer fusion and NSP scoring.

## Repository layout

    uniprot/uniprot.xlsx            PTM site–disease association records (1542 rows)
    uniprot/aligned_matrices.xlsx   aligned relation / similarity matrices
    gip.py                          10-fold split + fold-wise GIP similarities
    net.py                          NSP projection scores (weights wp=0.7 / wd=0.4)
    gcn.py                          GCN + Transformer model, GCN/NSP fusion (0.7 / 0.3)
    wknkn.py                        WKNKN density completion
    figures/pipeline_workflow.pdf   overview of the overall pipeline

## Requirements

    pip install -r requirements.txt

## Run

    python gip.py
    python net.py
    python gcn.py

`gip.py` reads `uniprot/aligned_matrices.xlsx` and writes `uniprot/gip_similarity_results/`.
`net.py` reads the fold files and writes `uniprot/projection_scores_weight/projection_scores_weight_wp0.7_wd0.4/`.
`gcn.py` reads the fold files and NSP matrices, then writes
`uniprot/gcn_nsp_combine_results/` (per-fold predictions, `roc_pr_summary.xlsx`,
`compare_results/ours_roc_data.pkl`).

## Expected results (10-fold mean)

    AUROC  0.8902
    AUPR   0.8832
