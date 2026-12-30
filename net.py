import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    accuracy_score,
    recall_score,
    matthews_corrcoef,
)

from wknkn import WKNKN


def _sigmoid_normalize_matrix(matrix):
    x = np.clip(matrix, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


class ContinuousRelationProjection:
    def __init__(self, relation_matrix, disease_similarity, protein_similarity):
        self.PD = relation_matrix
        self.PS = protein_similarity
        self.DS = disease_similarity
        self.n_proteins, self.n_diseases = self.PD.shape

    def protein_similarity_projection(self):
        psp_matrix = np.zeros((self.n_proteins, self.n_diseases))
        protein_norms = np.linalg.norm(self.PD, axis=1)
        for i in range(self.n_proteins):
            for j in range(self.n_diseases):
                numerator = np.dot(self.PS[i, :], self.PD[:, j])
                denominator = protein_norms[i]
                if denominator > 1e-10:
                    psp_matrix[i, j] = numerator / denominator
        return psp_matrix

    def disease_similarity_projection(self):
        dsp_matrix = np.zeros((self.n_proteins, self.n_diseases))
        disease_norms = np.linalg.norm(self.PD, axis=0)
        for i in range(self.n_proteins):
            for j in range(self.n_diseases):
                numerator = np.dot(self.DS[j, :], self.PD[i, :])
                denominator = disease_norms[j]
                if denominator > 1e-10:
                    dsp_matrix[i, j] = numerator / denominator
        return dsp_matrix

    def integrated_projection_score(self):
        psp_matrix = self.protein_similarity_projection()
        dsp_matrix = self.disease_similarity_projection()
        protein_sim_norms = np.linalg.norm(self.PS, axis=1)
        disease_sim_norms = np.linalg.norm(self.DS, axis=1)
        nsp_matrix = np.zeros((self.n_proteins, self.n_diseases))
        for i in range(self.n_proteins):
            for j in range(self.n_diseases):
                numerator = psp_matrix[i, j] + dsp_matrix[i, j]
                denominator = protein_sim_norms[i] + disease_sim_norms[j]
                if denominator > 1e-10:
                    nsp_matrix[i, j] = numerator / denominator
        return nsp_matrix, psp_matrix, dsp_matrix


def load_external_similarity_matrices(aligned_file):
    pssm_df = pd.read_excel(aligned_file, sheet_name="protein_similarity_aligned", index_col=0)
    meshid_df = pd.read_excel(aligned_file, sheet_name="disease_similarity_aligned", index_col=0)
    return pssm_df.values, meshid_df.values, pssm_df.index.tolist(), meshid_df.index.tolist()


def load_fold_data(fold_dir, fold_num):
    relation_df = pd.read_excel(
        os.path.join(fold_dir, f"fold_{fold_num}_masked_relationship_matrix.xlsx"), index_col=0
    )
    protein_sim_df = pd.read_excel(
        os.path.join(fold_dir, f"fold_{fold_num}_protein_similarity.xlsx"), index_col=0
    )
    disease_sim_df = pd.read_excel(
        os.path.join(fold_dir, f"fold_{fold_num}_disease_similarity.xlsx"), index_col=0
    )
    protein_labels = relation_df.index.tolist()
    disease_labels = relation_df.columns.tolist()
    protein_gip_similarity = protein_sim_df.loc[protein_labels, protein_labels].values
    disease_gip_similarity = disease_sim_df.loc[disease_labels, disease_labels].values
    return relation_df.values, disease_gip_similarity, protein_gip_similarity, protein_labels, disease_labels


def process_single_fold(fold_dir, fold_num, output_dir, pssm_similarity, meshid_similarity,
                        external_protein_labels, external_disease_labels):
    relation_matrix, disease_gip_sim, protein_gip_sim, protein_labels, disease_labels = \
        load_fold_data(fold_dir, fold_num)

    protein_idx_map = {label: idx for idx, label in enumerate(external_protein_labels)}
    disease_idx_map = {label: idx for idx, label in enumerate(external_disease_labels)}
    protein_indices = [protein_idx_map[label] for label in protein_labels]
    disease_indices = [disease_idx_map[label] for label in disease_labels]

    pssm_aligned = pssm_similarity[np.ix_(protein_indices, protein_indices)]
    meshid_aligned = meshid_similarity[np.ix_(disease_indices, disease_indices)]

    protein_weight = 0.7
    disease_weight = 0.4
    protein_weighted_similarity = protein_weight * protein_gip_sim + (1 - protein_weight) * pssm_aligned
    disease_weighted_similarity = disease_weight * disease_gip_sim + (1 - disease_weight) * meshid_aligned

    dense_relation_matrix = WKNKN(
        relation_matrix, protein_weighted_similarity, disease_weighted_similarity, 20, 0.7
    )

    projector = ContinuousRelationProjection(
        dense_relation_matrix, disease_weighted_similarity, protein_weighted_similarity
    )
    nsp_matrix, psp_matrix, dsp_matrix = projector.integrated_projection_score()
    psp_matrix = _sigmoid_normalize_matrix(psp_matrix)
    dsp_matrix = _sigmoid_normalize_matrix(dsp_matrix)
    nsp_matrix = _sigmoid_normalize_matrix(nsp_matrix)

    fold_output_dir = os.path.join(output_dir, f"fold_{fold_num}")
    os.makedirs(fold_output_dir, exist_ok=True)

    pd.DataFrame(nsp_matrix, index=protein_labels, columns=disease_labels).to_excel(
        os.path.join(fold_output_dir, f"fold_{fold_num}_nsp_matrix.xlsx")
    )

    test_df = pd.read_excel(os.path.join(fold_dir, f"fold_{fold_num}_test_details.xlsx"))
    protein_idx = test_df["Protein_Index"].astype(int).values
    disease_idx = test_df["Disease_Index"].astype(int).values
    test_df["NSP_Score"] = nsp_matrix[protein_idx, disease_idx]
    test_df.to_excel(
        os.path.join(fold_output_dir, f"fold_{fold_num}_test_nsp_scores.xlsx"), index=False
    )

    return {
        "fold": fold_num,
        "nsp_matrix": nsp_matrix,
        "psp_matrix": psp_matrix,
        "dsp_matrix": dsp_matrix,
        "protein_labels": protein_labels,
        "disease_labels": disease_labels,
    }


def process_all_folds(fold_dir, aligned_file, n_folds=10, output_dir=None):
    if output_dir is None:
        output_dir = os.path.join(fold_dir, "projection_scores")

    pssm_similarity, meshid_similarity, external_protein_labels, external_disease_labels = \
        load_external_similarity_matrices(aligned_file)

    all_results = []
    for fold_num in range(1, n_folds + 1):
        result = process_single_fold(
            fold_dir, fold_num, output_dir,
            pssm_similarity, meshid_similarity,
            external_protein_labels, external_disease_labels,
        )
        all_results.append(result)
    return all_results


def evaluate_roc_pr_for_folds(scores_dir, n_folds=10, label_column="Label",
                              score_column="NSP_Score", binary_threshold=0.5):
    fallback_label_cols = ["Label", "True_Label", "label", "Y_true", "GroundTruth"]
    summary_rows = []
    all_fprs, all_tprs, all_aucs = [], [], []
    all_recalls, all_precisions, all_aps = [], [], []

    for fold_num in range(1, n_folds + 1):
        file_path = os.path.join(
            scores_dir, f"fold_{fold_num}", f"fold_{fold_num}_test_nsp_scores.xlsx"
        )
        df = pd.read_excel(file_path)
        lbl_col = label_column
        if lbl_col is None or lbl_col not in df.columns:
            lbl_col = next((col for col in fallback_label_cols if col in df.columns), None)

        y_true_raw = pd.to_numeric(df[lbl_col], errors="coerce").fillna(0).astype(float).values
        y_true = (y_true_raw > 0).astype(int)
        y_score = df[score_column].astype(float).values
        y_pred = (y_score >= binary_threshold).astype(int)

        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        all_fprs.append(fpr)
        all_tprs.append(tpr)
        all_aucs.append(float(roc_auc))
        all_recalls.append(recall)
        all_precisions.append(precision)
        all_aps.append(float(ap))

        summary_rows.append({
            "fold": fold_num,
            "num_samples": len(df),
            "num_positive": int(np.sum(y_true == 1)),
            "num_negative": int(np.sum(y_true == 0)),
            "auc": float(roc_auc),
            "average_precision": float(ap),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
        })

    summary_df = pd.DataFrame(summary_rows)
    mean_row = {
        "fold": "Mean ± Std",
        "num_samples": int(summary_df["num_samples"].mean()),
        "num_positive": int(summary_df["num_positive"].mean()),
        "num_negative": int(summary_df["num_negative"].mean()),
        "auc": float(summary_df["auc"].mean()),
        "average_precision": float(summary_df["average_precision"].mean()),
        "f1_score": float(summary_df["f1_score"].mean()),
        "accuracy": float(summary_df["accuracy"].mean()),
        "recall": float(summary_df["recall"].mean()),
        "mcc": float(summary_df["mcc"].mean()),
    }
    summary_df = pd.concat([summary_df, pd.DataFrame([mean_row])], ignore_index=True)
    summary_df.to_excel(os.path.join(scores_dir, "roc_pr_summary.xlsx"), index=False)

    compare_results_dir = os.path.join(scores_dir, "compare_results")
    os.makedirs(compare_results_dir, exist_ok=True)
    with open(os.path.join(compare_results_dir, "ours_roc_data.pkl"), "wb") as f:
        pickle.dump({
            "fpr": [[float(v) for v in arr] for arr in all_fprs],
            "tpr": [[float(v) for v in arr] for arr in all_tprs],
            "auc": all_aucs,
            "recall": [[float(v) for v in arr] for arr in all_recalls],
            "precision": [[float(v) for v in arr] for arr in all_precisions],
            "aupr": all_aps,
            "meta": {},
        }, f)


def main_analysis():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pos_dir = os.path.join(base_dir, "uniprot")
    fold_dir = os.path.join(pos_dir, "gip_similarity_results")
    aligned_file = os.path.join(pos_dir, "aligned_matrices.xlsx")
    base_output_dir = os.path.join(pos_dir, "projection_scores_weight")
    output_dir = os.path.join(base_output_dir, "projection_scores_weight_wp0.7_wd0.4")

    process_all_folds(fold_dir, aligned_file, n_folds=10, output_dir=output_dir)
    evaluate_roc_pr_for_folds(output_dir, n_folds=10, label_column="Label",
                              score_column="NSP_Score", binary_threshold=0.5)


if __name__ == "__main__":
    main_analysis()
