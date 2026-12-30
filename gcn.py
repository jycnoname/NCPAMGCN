import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    auc,
    average_precision_score,
    f1_score,
    accuracy_score,
    recall_score,
    matthews_corrcoef,
)
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from wknkn import WKNKN


def _undirected_topk_edges_from_similarity(sim, k):
    sim = np.asarray(sim, dtype=np.float64)
    n = sim.shape[0]
    k_eff = min(int(k), n - 1)
    undirected = set()
    for i in range(n):
        row = sim[i].copy()
        row[i] = -np.inf
        if k_eff >= n - 1:
            js = np.argsort(-row)[:k_eff]
        else:
            js = np.argpartition(-row, k_eff - 1)[:k_eff]
        for j in js:
            j = int(j)
            if not np.isfinite(row[j]):
                continue
            a, b = (i, j) if i < j else (j, i)
            undirected.add((a, b))
    src, dst = [], []
    for a, b in undirected:
        src.extend([a, b])
        dst.extend([b, a])
    edge_index = torch.LongTensor([src, dst]).contiguous()
    return edge_index, None


def _bipartite_pd_all_edges(mat, n_proteins, n_diseases):
    mat = np.asarray(mat)
    src, dst = [], []
    for i in range(n_proteins):
        for j in range(n_diseases):
            if mat[i, j] > 0:
                src.extend([i, n_proteins + j])
                dst.extend([n_proteins + j, i])
    edge_index = torch.LongTensor([src, dst]).contiguous()
    return edge_index, None


def build_graph_data(relationship_matrix, protein_similarity, disease_similarity,
                     masked_relationship_matrix=None, init_edge_top_k=10,
                     wknkn_k=20, wknkn_eta=0.7):
    n_proteins, n_diseases = relationship_matrix.shape

    feature_matrix = masked_relationship_matrix if masked_relationship_matrix is not None \
        else relationship_matrix
    pd_edge_mat = np.asarray(feature_matrix, dtype=np.float64)
    feature_matrix = WKNKN(
        feature_matrix, protein_similarity, disease_similarity, wknkn_k, wknkn_eta
    )

    protein_features = torch.FloatTensor(np.asarray(feature_matrix, dtype=np.float64))
    disease_features = torch.FloatTensor(np.asarray(feature_matrix.T, dtype=np.float64))

    edge_index_pp, _ = _undirected_topk_edges_from_similarity(protein_similarity, init_edge_top_k)
    edge_index_dd, _ = _undirected_topk_edges_from_similarity(disease_similarity, init_edge_top_k)
    edge_index_pd, _ = _bipartite_pd_all_edges(pd_edge_mat, n_proteins, n_diseases)

    data_pp = Data(x=protein_features.clone(), edge_index=edge_index_pp)
    data_dd = Data(x=disease_features.clone(), edge_index=edge_index_dd)
    data_pd = Data(edge_index=edge_index_pd)
    data_pd.x_protein = protein_features.clone()
    data_pd.x_disease = disease_features.clone()
    return data_pp, data_dd, data_pd, n_proteins, n_diseases


def _run_gcn_stack(convs, x, edge_index, edge_weight, dropout):
    for conv in convs[:-1]:
        x = conv(x, edge_index, edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=dropout, training=convs[0].training)
    x = convs[-1](x, edge_index, edge_weight)
    return x


class GCNModel(nn.Module):
    def __init__(self, feat_dim_protein, feat_dim_disease, unified_in_dim, hidden_dim, output_dim,
                 num_layers=2, dropout=0.5, fusion_nhead=4):
        super(GCNModel, self).__init__()
        self.dropout = dropout
        self.proj_p = nn.Linear(feat_dim_protein, unified_in_dim)
        self.proj_d = nn.Linear(feat_dim_disease, unified_in_dim)

        def _make_convs():
            convs = nn.ModuleList()
            if num_layers == 1:
                convs.append(GCNConv(unified_in_dim, output_dim))
            else:
                convs.append(GCNConv(unified_in_dim, hidden_dim))
                for _ in range(num_layers - 2):
                    convs.append(GCNConv(hidden_dim, hidden_dim))
                convs.append(GCNConv(hidden_dim, output_dim))
            return convs

        self.convs_pp = _make_convs()
        self.convs_dd = _make_convs()
        self.convs_pd = _make_convs()

        nh = max(1, int(fusion_nhead))
        d_model = int(output_dim)
        while d_model % nh != 0:
            d_model += 1
        self.fusion_token_in = nn.Linear(output_dim, d_model)
        self.fusion_encoder = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nh,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_token_out = nn.Linear(d_model, output_dim)

    def forward(self, x_pp, x_dd, x_pd_prot, x_pd_dis, n_proteins, n_diseases,
                edge_index_pp, edge_attr_pp, edge_index_dd, edge_attr_dd, edge_index_pd, edge_attr_pd):
        n_p, n_d = n_proteins, n_diseases
        xp = self.proj_p(x_pp)
        xd = self.proj_d(x_dd)

        h_pp = _run_gcn_stack(self.convs_pp, xp, edge_index_pp, None, self.dropout)
        h_dd = _run_gcn_stack(self.convs_dd, xd, edge_index_dd, None, self.dropout)

        x_pd = torch.cat([self.proj_p(x_pd_prot), self.proj_d(x_pd_dis)], dim=0)
        h_pd = _run_gcn_stack(self.convs_pd, x_pd, edge_index_pd, None, self.dropout)

        h_pd_p, h_pd_d = h_pd[:n_p], h_pd[n_p:]
        mean_dd = h_dd.mean(dim=0, keepdim=True).expand(n_p, -1)
        mean_pp = h_pp.mean(dim=0, keepdim=True).expand(n_d, -1)
        stack_p = torch.stack([h_pp, mean_dd, h_pd_p], dim=1)
        stack_d = torch.stack([mean_pp, h_dd, h_pd_d], dim=1)
        out_p = self._fuse(stack_p)
        out_d = self._fuse(stack_d)
        return torch.cat([out_p, out_d], dim=0)

    def _fuse(self, tokens):
        h = self.fusion_token_in(tokens)
        h = self.fusion_encoder(h)
        h = h.mean(dim=1)
        return self.fusion_token_out(h)

    def decode_scores(self, protein_emb, disease_emb):
        return torch.matmul(protein_emb, disease_emb.T)


def predict_scores(model, data_pp, data_dd, data_pd, n_proteins, n_diseases, device, normalize_scores=True):
    model.eval()
    edge_index_pp = data_pp.edge_index.to(device)
    edge_attr_pp = data_pp.edge_attr.to(device) if data_pp.edge_attr is not None else None
    edge_index_dd = data_dd.edge_index.to(device)
    edge_attr_dd = data_dd.edge_attr.to(device) if data_dd.edge_attr is not None else None
    edge_index_pd = data_pd.edge_index.to(device)
    edge_attr_pd = data_pd.edge_attr.to(device) if data_pd.edge_attr is not None else None

    with torch.no_grad():
        x_pp = data_pp.x.to(device)
        x_dd = data_dd.x.to(device)
        x_pd_p = data_pd.x_protein.to(device)
        x_pd_d = data_pd.x_disease.to(device)
        node_embeddings = model(
            x_pp, x_dd, x_pd_p, x_pd_d, n_proteins, n_diseases,
            edge_index_pp, edge_attr_pp, edge_index_dd, edge_attr_dd, edge_index_pd, edge_attr_pd,
        )
        protein_embeddings = node_embeddings[:n_proteins]
        disease_embeddings = node_embeddings[n_proteins:]
        logits = model.decode_scores(protein_embeddings, disease_embeddings)
        scores = torch.sigmoid(logits).cpu().numpy() if normalize_scores else logits.cpu().numpy()
    return scores


def train_model(model, data_pp, data_dd, data_pd, n_proteins, n_diseases, relationship_matrix,
                train_mask, device, epochs=600, lr=1e-3):
    model = model.to(device)
    edge_index_pp = data_pp.edge_index.to(device)
    edge_attr_pp = data_pp.edge_attr.to(device) if data_pp.edge_attr is not None else None
    edge_index_dd = data_dd.edge_index.to(device)
    edge_attr_dd = data_dd.edge_attr.to(device) if data_dd.edge_attr is not None else None
    edge_index_pd = data_pd.edge_index.to(device)
    edge_attr_pd = data_pd.edge_attr.to(device) if data_pd.edge_attr is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    true_labels = torch.FloatTensor(relationship_matrix.astype(int)).to(device)
    train_mask_tensor = torch.BoolTensor(train_mask).to(device)

    x_pp = data_pp.x.to(device)
    x_dd = data_dd.x.to(device)
    x_pd_p = data_pd.x_protein.to(device)
    x_pd_d = data_pd.x_disease.to(device)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        node_embeddings = model(
            x_pp, x_dd, x_pd_p, x_pd_d, n_proteins, n_diseases,
            edge_index_pp, edge_attr_pp, edge_index_dd, edge_attr_dd, edge_index_pd, edge_attr_pd,
        )
        protein_embeddings = node_embeddings[:n_proteins]
        disease_embeddings = node_embeddings[n_proteins:]
        pred_scores = model.decode_scores(protein_embeddings, disease_embeddings)
        loss = F.binary_cross_entropy_with_logits(
            pred_scores[train_mask_tensor], true_labels[train_mask_tensor]
        )
        loss.backward()
        optimizer.step()
    return model


def load_fold_split_from_net(fold_dir, fold_num):
    relation_file = os.path.join(fold_dir, f"fold_{fold_num}_masked_relationship_matrix.xlsx")
    protein_sim_file = os.path.join(fold_dir, f"fold_{fold_num}_protein_similarity.xlsx")
    disease_sim_file = os.path.join(fold_dir, f"fold_{fold_num}_disease_similarity.xlsx")
    test_details_file = os.path.join(fold_dir, f"fold_{fold_num}_test_details.xlsx")

    relation_df = pd.read_excel(relation_file, index_col=0)
    protein_sim_df = pd.read_excel(protein_sim_file, index_col=0)
    disease_sim_df = pd.read_excel(disease_sim_file, index_col=0)
    test_df = pd.read_excel(test_details_file)

    protein_names_fold = relation_df.index.tolist()
    disease_names_fold = relation_df.columns.tolist()
    masked_relationship_matrix = relation_df.values.astype(float)
    protein_similarity = protein_sim_df.loc[protein_names_fold, protein_names_fold].values.astype(float)
    disease_similarity = disease_sim_df.loc[disease_names_fold, disease_names_fold].values.astype(float)

    protein_idx = test_df["Protein_Index"].astype(int).values
    disease_idx = test_df["Disease_Index"].astype(int).values
    n_proteins, n_diseases = masked_relationship_matrix.shape

    val_mask = np.zeros((n_proteins, n_diseases), dtype=bool)
    val_mask[protein_idx, disease_idx] = True
    train_mask = ~val_mask

    relationship_matrix_fold = masked_relationship_matrix.copy()
    label_col = next(
        (c for c in ["Label", "True_Label", "label", "Y_true", "GroundTruth"] if c in test_df.columns),
        None,
    )
    relationship_matrix_fold[protein_idx, disease_idx] = test_df[label_col].astype(float).values

    return (
        relationship_matrix_fold,
        masked_relationship_matrix,
        protein_similarity,
        disease_similarity,
        protein_names_fold,
        disease_names_fold,
        train_mask,
        val_mask,
        test_df,
    )


def evaluate_roc_pr_for_folds_gcn(scores_dir, n_folds=10, label_column="Label",
                                  score_column="GCN_Score", binary_threshold=0.5, meta=None):
    fallback_label_cols = ["Label", "True_Label", "label", "Y_true", "GroundTruth"]
    summary_rows = []
    all_fprs, all_tprs, all_aucs = [], [], []
    all_recalls, all_precisions, all_aps = [], [], []

    for fold_num in range(1, n_folds + 1):
        file_path = os.path.join(
            scores_dir, f"fold_{fold_num}", f"fold_{fold_num}_test_gcn_scores.xlsx"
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
            "meta": dict(meta or {}),
        }, f)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pos_dir = os.path.join(base_dir, "uniprot")
    net_folds_dir = os.path.join(pos_dir, "gip_similarity_results")
    nsp_dir = os.path.join(
        pos_dir, "projection_scores_weight", "projection_scores_weight_wp0.7_wd0.4"
    )
    output_dir = os.path.join(pos_dir, "gcn_nsp_combine_results")
    os.makedirs(output_dir, exist_ok=True)

    unified_gcn_in_dim = 64
    hidden_dim = 64
    output_dim = 32
    num_layers = 2
    dropout = 0.2
    init_edge_top_k = 10
    epochs = 600
    lr = 0.001
    wknkn_k = 20
    wknkn_eta = 0.7
    gcn_weight = 0.7
    nsp_weight = 0.3
    n_splits = 10
    binary_threshold = 0.5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold_num in range(1, n_splits + 1):
        (
            relationship_matrix,
            masked_relationship_matrix,
            protein_similarity,
            disease_similarity,
            protein_names,
            disease_names,
            train_mask,
            val_mask,
            test_df,
        ) = load_fold_split_from_net(net_folds_dir, fold_num)

        data_pp, data_dd, data_pd, n_proteins, n_diseases = build_graph_data(
            relationship_matrix,
            protein_similarity,
            disease_similarity,
            masked_relationship_matrix=masked_relationship_matrix,
            init_edge_top_k=init_edge_top_k,
            wknkn_k=wknkn_k,
            wknkn_eta=wknkn_eta,
        )

        model = GCNModel(
            int(data_pp.x.shape[1]),
            int(data_dd.x.shape[1]),
            unified_gcn_in_dim,
            hidden_dim,
            output_dim,
            num_layers,
            dropout,
        )
        model = train_model(
            model, data_pp, data_dd, data_pd, n_proteins, n_diseases,
            relationship_matrix, train_mask, device, epochs=epochs, lr=lr,
        )
        scores = predict_scores(
            model, data_pp, data_dd, data_pd, n_proteins, n_diseases, device, normalize_scores=True
        )

        nsp_path = os.path.join(nsp_dir, f"fold_{fold_num}", f"fold_{fold_num}_nsp_matrix.xlsx")
        nsp_df = pd.read_excel(nsp_path, index_col=0)
        nsp_df = nsp_df.reindex(index=protein_names, columns=disease_names).fillna(0.0)
        scores = (gcn_weight * scores + nsp_weight * nsp_df.values).astype(np.float64)

        fold_output_dir = os.path.join(output_dir, f"fold_{fold_num}")
        os.makedirs(fold_output_dir, exist_ok=True)
        pd.DataFrame(scores, index=protein_names, columns=disease_names).to_excel(
            os.path.join(fold_output_dir, f"fold_{fold_num}_prediction_scores.xlsx")
        )

        protein_idx = test_df["Protein_Index"].astype(int).values
        disease_idx = test_df["Disease_Index"].astype(int).values
        label_col = next(
            (c for c in ["Label", "True_Label", "label", "Y_true", "GroundTruth"] if c in test_df.columns),
            None,
        )
        labels_bin = (test_df[label_col].astype(float).values > 0).astype(int)

        val_test_df = test_df.copy()
        val_test_df["Protein"] = [protein_names[i] for i in protein_idx]
        val_test_df["Disease"] = [disease_names[j] for j in disease_idx]
        val_test_df["Label"] = labels_bin
        val_test_df["GCN_Score"] = scores[protein_idx, disease_idx]
        val_test_df.to_excel(
            os.path.join(fold_output_dir, f"fold_{fold_num}_test_gcn_scores.xlsx"), index=False
        )

    evaluate_roc_pr_for_folds_gcn(
        output_dir,
        n_folds=n_splits,
        label_column="Label",
        score_column="GCN_Score",
        binary_threshold=binary_threshold,
        meta={
            "wg": gcn_weight,
            "wn": nsp_weight,
            "epochs": epochs,
            "nsp_wp": 0.7,
            "nsp_wd": 0.4,
            "init_edge_top_k": init_edge_top_k,
        },
    )


if __name__ == "__main__":
    main()
