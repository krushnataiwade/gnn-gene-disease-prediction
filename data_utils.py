"""
data_utils.py
=============
Handles all data loading, graph construction, and train/val/test splitting
for the Gene–Disease link prediction task.
"""

import os
import json
import random
import numpy as np
import pandas as pd
import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import RandomLinkSplit
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Dict


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────
# Graph Builder
# ─────────────────────────────────────────────
class GeneDiseaseGraph:
    """
    Builds a bipartite-style graph from a CSV of gene–disease associations.

    CSV columns expected:
        gene_id, disease_id, gene_name, disease_name, association_score
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df: pd.DataFrame = None
        self.graph: nx.Graph = None
        self.node2idx: Dict[str, int] = {}
        self.idx2node: Dict[int, str] = {}
        self.node_type: Dict[int, str] = {}   # 'gene' | 'disease'
        self.node_name: Dict[int, str] = {}
        self.data: Data = None

    # ── Step 1: load ──────────────────────────
    def load_csv(self) -> pd.DataFrame:
        print(f"[INFO] Loading dataset from {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        print(f"[INFO] {len(self.df)} gene-disease pairs loaded.")
        print(f"[INFO] Unique genes   : {self.df['gene_id'].nunique()}")
        print(f"[INFO] Unique diseases: {self.df['disease_id'].nunique()}")
        return self.df

    # ── Step 2: build NetworkX graph ──────────
    def build_networkx_graph(self) -> nx.Graph:
        print("[INFO] Building NetworkX graph …")
        G = nx.Graph()

        for _, row in self.df.iterrows():
            g_id = f"gene_{row['gene_id']}"
            d_id = f"dis_{row['disease_id']}"
            G.add_node(g_id, node_type="gene",  name=row["gene_name"])
            G.add_node(d_id, node_type="disease", name=row["disease_name"])
            G.add_edge(g_id, d_id, weight=float(row["association_score"]))

        self.graph = G
        print(f"[INFO] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    # ── Step 3: convert to PyG Data ───────────
    def build_pyg_data(self) -> Data:
        print("[INFO] Converting to PyTorch Geometric Data …")

        # Assign integer indices to all nodes
        for idx, node in enumerate(self.graph.nodes()):
            self.node2idx[node] = idx
            self.idx2node[idx] = node
            attr = self.graph.nodes[node]
            self.node_type[idx] = attr["node_type"]
            self.node_name[idx] = attr["name"]

        num_nodes = len(self.node2idx)

        # Build edge list (undirected → both directions)
        edges_src, edges_dst = [], []
        for u, v in self.graph.edges():
            src, dst = self.node2idx[u], self.node2idx[v]
            edges_src.extend([src, dst])
            edges_dst.extend([dst, src])

        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        node_ids   = torch.arange(num_nodes, dtype=torch.long)

        # Dummy node features (identity will be learnt via Embedding layer)
        x = torch.eye(num_nodes, dtype=torch.float)

        self.data = Data(x=x, edge_index=edge_index, num_nodes=num_nodes,
                         node_ids=node_ids)
        print(f"[INFO] PyG Data: {self.data}")
        return self.data

    # ── Step 4: train/val/test split ──────────
    def split_data(self, val_ratio: float = 0.1,
                   test_ratio: float = 0.1) -> Tuple[Data, Data, Data]:
        print("[INFO] Splitting edges into train / val / test …")
        transform = RandomLinkSplit(
            num_val=val_ratio,
            num_test=test_ratio,
            is_undirected=True,
            add_negative_train_samples=True,
            neg_sampling_ratio=1.0,
        )
        train_data, val_data, test_data = transform(self.data)
        print(f"[INFO] Train edges : {train_data.edge_label_index.shape[1]}")
        print(f"[INFO] Val   edges : {val_data.edge_label_index.shape[1]}")
        print(f"[INFO] Test  edges : {test_data.edge_label_index.shape[1]}")
        return train_data, val_data, test_data

    # ── Convenience: save mappings ─────────────
    def save_mappings(self, save_dir: str = "models"):
        os.makedirs(save_dir, exist_ok=True)
        meta = {
            "node2idx":  self.node2idx,
            "idx2node":  {str(k): v for k, v in self.idx2node.items()},
            "node_type": {str(k): v for k, v in self.node_type.items()},
            "node_name": {str(k): v for k, v in self.node_name.items()},
        }
        with open(os.path.join(save_dir, "graph_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[INFO] Graph metadata saved to {save_dir}/graph_meta.json")

    # ── Full pipeline ─────────────────────────
    def build(self, save_dir: str = "models") -> Tuple[Data, Data, Data, "GeneDiseaseGraph"]:
        self.load_csv()
        self.build_networkx_graph()
        self.build_pyg_data()
        self.save_mappings(save_dir)
        return self.split_data()


# ─────────────────────────────────────────────
# Helper: load saved metadata
# ─────────────────────────────────────────────
def load_graph_meta(meta_path: str = "models/graph_meta.json") -> dict:
    with open(meta_path, "r") as f:
        return json.load(f)
