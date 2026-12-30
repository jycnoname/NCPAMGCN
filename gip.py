import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold

from wknkn import WKNKN


class GIPSimilarity:
    def __init__(self, gamma_prime=1.0):
        self.gamma_prime = gamma_prime
        self.gamma = None

    def calculate_gamma(self, entity_vectors):
        n = entity_vectors.shape[0]
        norm_squared_sum = np.sum(np.linalg.norm(entity_vectors, axis=1) ** 2)
        return self.gamma_prime / (norm_squared_sum / n)

    def compute_gip_similarity(self, entity_vectors):
        if self.gamma is None:
            self.gamma = self.calculate_gamma(entity_vectors)
        pairwise_dists = cdist(entity_vectors, entity_vectors, "sqeuclidean")
        return np.exp(-self.gamma * pairwise_dists)


def load_aligned_matrices(aligned_file):
    relation_df = pd.read_excel(aligned_file, sheet_name="relation_matrix_aligned", index_col=0)
    protein_names = relation_df.index.tolist()
    disease_names = relation_df.columns.tolist()
    relationship_matrix = relation_df.values

    protein_sim_df = pd.read_excel(aligned_file, sheet_name="protein_similarity_aligned", index_col=0)
    protein_similarity = protein_sim_df.loc[protein_names, protein_names].values

    disease_sim_df = pd.read_excel(aligned_file, sheet_name="disease_similarity_aligned", index_col=0)
    disease_similarity = disease_sim_df.loc[disease_names, disease_names].values
    return relationship_matrix, protein_similarity, disease_similarity, protein_names, disease_names


def balanced_cross_validation(aligned_file, n_splits=10, gamma_prime=1.0, wknkn_k=20, wknkn_eta=0.7):
    relationship_matrix, protein_similarity, disease_similarity, protein_names, disease_names = \
        load_aligned_matrices(aligned_file)

    n_proteins, n_diseases = relationship_matrix.shape
    positive_pairs, negative_pairs = [], []
    for i in range(n_proteins):
        for j in range(n_diseases):
            if relationship_matrix[i, j] > 0:
                positive_pairs.append((i, j))
            else:
                negative_pairs.append((i, j))
    positive_pairs = np.array(positive_pairs)
    negative_pairs = np.array(negative_pairs)

    positive_kf = KFold(n_splits=n_splits, shuffle=True, random_state=66)
    fold_results = []
    fold_num = 0
    for _, positive_test_idx in positive_kf.split(positive_pairs):
        fold_num += 1
        positive_test_pairs = positive_pairs[positive_test_idx]
        n_positive_test = len(positive_test_pairs)
        n_negative_test = n_positive_test

        np.random.seed(66 + fold_num)
        negative_test_indices = np.random.choice(len(negative_pairs), size=n_negative_test, replace=False)
        negative_test_pairs = negative_pairs[negative_test_indices]

        test_pairs = np.vstack([positive_test_pairs, negative_test_pairs])
        y_test = np.hstack([np.ones(n_positive_test), np.zeros(n_negative_test)])

        train_relationship_matrix = relationship_matrix.copy()
        for i, j in positive_test_pairs:
            train_relationship_matrix[i, j] = 0
        masked_relationship_matrix = train_relationship_matrix.copy()

        train_relationship_matrix = WKNKN(
            train_relationship_matrix, protein_similarity, disease_similarity, wknkn_k, wknkn_eta
        )

        disease_gip_model = GIPSimilarity(gamma_prime=gamma_prime)
        disease_gip_similarity = disease_gip_model.compute_gip_similarity(train_relationship_matrix.T)

        protein_gip_model = GIPSimilarity(gamma_prime=gamma_prime)
        protein_gip_similarity = protein_gip_model.compute_gip_similarity(train_relationship_matrix)

        fold_results.append({
            "fold": fold_num - 1,
            "disease_similarity": disease_gip_similarity.copy(),
            "protein_similarity": protein_gip_similarity.copy(),
            "test_pairs": test_pairs.copy(),
            "test_labels": y_test.copy(),
            "train_relationship_matrix": train_relationship_matrix.copy(),
            "masked_relationship_matrix": masked_relationship_matrix.copy(),
        })
    return fold_results, protein_names, disease_names


def save_results(fold_results, protein_names, disease_names, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for fr in fold_results:
        fold = fr["fold"] + 1
        pd.DataFrame(fr["disease_similarity"], index=disease_names, columns=disease_names).to_excel(
            os.path.join(output_dir, f"fold_{fold}_disease_similarity.xlsx")
        )
        pd.DataFrame(fr["protein_similarity"], index=protein_names, columns=protein_names).to_excel(
            os.path.join(output_dir, f"fold_{fold}_protein_similarity.xlsx")
        )

        test_rows = []
        for (pi, dj), label in zip(fr["test_pairs"], fr["test_labels"]):
            test_rows.append({
                "Protein_Index": int(pi),
                "Disease_Index": int(dj),
                "Protein": protein_names[pi],
                "Disease": disease_names[dj],
                "True_Label": int(label),
            })
        pd.DataFrame(test_rows).to_excel(
            os.path.join(output_dir, f"fold_{fold}_test_details.xlsx"), index=False
        )

        pd.DataFrame(fr["train_relationship_matrix"], index=protein_names, columns=disease_names).to_excel(
            os.path.join(output_dir, f"fold_{fold}_train_relationship_matrix.xlsx")
        )
        pd.DataFrame(fr["masked_relationship_matrix"], index=protein_names, columns=disease_names).to_excel(
            os.path.join(output_dir, f"fold_{fold}_masked_relationship_matrix.xlsx")
        )


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    aligned_file = os.path.join(base_dir, "uniprot", "aligned_matrices.xlsx")
    output_dir = os.path.join(base_dir, "uniprot", "gip_similarity_results")

    fold_results, protein_names, disease_names = balanced_cross_validation(aligned_file)
    save_results(fold_results, protein_names, disease_names, output_dir)


if __name__ == "__main__":
    main()
