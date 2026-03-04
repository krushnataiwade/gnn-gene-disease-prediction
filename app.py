"""
app.py
======
Flask REST API for Gene–Disease link prediction.

Endpoints:
    GET  /                        → serve frontend HTML
    GET  /api/health              → health check
    GET  /api/nodes               → list all genes & diseases
    POST /api/predict             → predict gene–disease association
    GET  /api/graph/stats         → graph statistics
    GET  /api/top_predictions/<gene_id>  → top predicted diseases for a gene

Run:
    python app.py
"""
from flask import Flask, request, jsonify, render_template

import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from models.gnn_model import GNNLinkPrediction
from data_utils import GeneDiseaseGraph, load_graph_meta

# ─────────────────────────────────────────────
# Flask app setup
# ─────────────────────────────────────────────
app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "models"

# ─────────────────────────────────────────────
# Global state (loaded once at startup)
# ─────────────────────────────────────────────
model: GNNLinkPrediction = None
graph_builder: GeneDiseaseGraph = None
meta: dict = None
node_ids_tensor: torch.Tensor = None
edge_index_tensor: torch.Tensor = None


def load_everything():
    """Load model weights, graph data, and metadata."""
    global model, graph_builder, meta, node_ids_tensor, edge_index_tensor

    # ── Load metadata ──────────────────────────
    meta_path = os.path.join(MODEL_DIR, "graph_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "graph_meta.json not found. Run train.py first."
        )
    meta = load_graph_meta(meta_path)

    # ── Rebuild graph (for edge_index) ─────────
    graph_builder = GeneDiseaseGraph("data/gene_disease.csv")
    graph_builder.load_csv()
    graph_builder.build_networkx_graph()
    graph_builder.build_pyg_data()

    num_nodes = graph_builder.data.num_nodes
    node_ids_tensor  = graph_builder.data.node_ids.to(DEVICE)
    edge_index_tensor = graph_builder.data.edge_index.to(DEVICE)

    # ── Load model ─────────────────────────────
    model = GNNLinkPrediction(
        num_nodes       = num_nodes,
        in_channels     = 64,
        hidden_channels = 128,
        out_channels    = 64,
        num_layers      = 3,
        dropout         = 0.0,   # disable at inference
    ).to(DEVICE)

    weights_path = os.path.join(MODEL_DIR, "best_model.pt")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            "best_model.pt not found. Run train.py first."
        )
    model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE)
    )
    model.eval()
    print(f"[API] Model loaded on {DEVICE}. Ready to serve.")


# ─────────────────────────────────────────────
# Prediction helper
# ─────────────────────────────────────────────
@torch.no_grad()
def predict_association(gene_key: str, disease_key: str):
    """
    Returns (prediction: 0/1, probability: float).
    Raises KeyError if node not in graph.
    """
    node2idx = meta["node2idx"]

    if gene_key not in node2idx:
        raise KeyError(f"Gene node '{gene_key}' not found in graph.")
    if disease_key not in node2idx:
        raise KeyError(f"Disease node '{disease_key}' not found in graph.")

    src_idx = node2idx[gene_key]
    dst_idx = node2idx[disease_key]

    edge_label_index = torch.tensor([[src_idx], [dst_idx]],
                                    dtype=torch.long).to(DEVICE)

    logit = model(node_ids_tensor, edge_index_tensor, edge_label_index)
    prob  = torch.sigmoid(logit).item()
    pred  = int(prob >= 0.5)
    return pred, round(prob, 4)


# ─────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend HTML page."""
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(DEVICE),
                    "model_loaded": model is not None})


@app.route("/api/nodes", methods=["GET"])
def get_nodes():
    """Return all genes and diseases in the graph."""
    genes, diseases = [], []
    for idx_str, ntype in meta["node_type"].items():
        name = meta["node_name"][idx_str]
        raw  = meta["idx2node"][idx_str]          # e.g. "gene_GENE001"
        node_id = raw.split("_", 1)[1]            # "GENE001"
        entry = {"id": node_id, "name": name, "node_key": raw}
        if ntype == "gene":
            genes.append(entry)
        else:
            diseases.append(entry)

    return jsonify({"genes": genes, "diseases": diseases,
                    "total_genes": len(genes),
                    "total_diseases": len(diseases)})


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Body (JSON):
        { "gene_id": "GENE001", "disease_id": "DIS001" }
        or
        { "gene_name": "BRCA1", "disease_name": "Breast Cancer" }

    Response:
        { "gene": "BRCA1", "disease": "Breast Cancer",
          "prediction": 1, "probability": 0.93,
          "confidence": "High",
          "interpretation": "..." }
    """
    body = request.get_json(force=True, silent=True) or {}

    # ── Resolve node keys ──────────────────────
    gene_key    = None
    disease_key = None

    # by raw ID
    if "gene_id" in body:
        gene_key = f"gene_{body['gene_id'].upper()}"
    if "disease_id" in body:
        disease_key = f"dis_{body['disease_id'].upper()}"

    # by name (case-insensitive search)
    if not gene_key and "gene_name" in body:
        target = body["gene_name"].lower()
        for idx_str, ntype in meta["node_type"].items():
            if ntype == "gene" and meta["node_name"][idx_str].lower() == target:
                gene_key = meta["idx2node"][idx_str]
                break

    if not disease_key and "disease_name" in body:
        target = body["disease_name"].lower()
        for idx_str, ntype in meta["node_type"].items():
            if ntype == "disease" and meta["node_name"][idx_str].lower() == target:
                disease_key = meta["idx2node"][idx_str]
                break

    if not gene_key or not disease_key:
        return jsonify({"error": "Provide gene_id/gene_name AND disease_id/disease_name."}), 400

    # ── Run prediction ─────────────────────────
    try:
        pred, prob = predict_association(gene_key, disease_key)
    except KeyError as e:
        return jsonify({"error": str(e)}), 404

    # ── Confidence label ───────────────────────
    if prob >= 0.80:
        confidence = "Very High"
    elif prob >= 0.60:
        confidence = "High"
    elif prob >= 0.40:
        confidence = "Moderate"
    else:
        confidence = "Low"

    # Resolve readable names
    gene_node_name    = meta["node_name"].get(
        str(meta["node2idx"][gene_key]), gene_key)
    disease_node_name = meta["node_name"].get(
        str(meta["node2idx"][disease_key]), disease_key)

    interpretation = (
        f"The model {'predicts an association' if pred == 1 else 'does NOT predict an association'} "
        f"between {gene_node_name} and {disease_node_name} "
        f"with {confidence.lower()} confidence ({prob * 100:.1f}%)."
    )

    return jsonify({
        "gene":          gene_node_name,
        "disease":       disease_node_name,
        "prediction":    pred,
        "probability":   prob,
        "confidence":    confidence,
        "interpretation": interpretation,
    })


@app.route("/api/top_predictions/<gene_id>", methods=["GET"])
def top_predictions(gene_id: str):
    """Return top N predicted diseases for a given gene."""
    limit    = int(request.args.get("limit", 5))
    gene_key = f"gene_{gene_id.upper()}"

    if gene_key not in meta["node2idx"]:
        return jsonify({"error": f"Gene '{gene_id}' not found."}), 404

    results = []
    for idx_str, ntype in meta["node_type"].items():
        if ntype != "disease":
            continue
        disease_key = meta["idx2node"][idx_str]
        try:
            pred, prob = predict_association(gene_key, disease_key)
            results.append({
                "disease":     meta["node_name"][idx_str],
                "disease_key": disease_key,
                "probability": prob,
                "prediction":  pred,
            })
        except Exception:
            continue

    results.sort(key=lambda x: x["probability"], reverse=True)
    return jsonify({
        "gene":        meta["node_name"][str(meta["node2idx"][gene_key])],
        "predictions": results[:limit],
    })


@app.route("/api/graph/stats", methods=["GET"])
def graph_stats():
    """Return basic graph statistics."""
    num_nodes    = len(meta["node2idx"])
    num_genes    = sum(1 for v in meta["node_type"].values() if v == "gene")
    num_diseases = sum(1 for v in meta["node_type"].values() if v == "disease")

    return jsonify({
        "total_nodes":    num_nodes,
        "total_genes":    num_genes,
        "total_diseases": num_diseases,
        "total_edges":    graph_builder.graph.number_of_edges() if graph_builder else "N/A",
        "device":         str(DEVICE),
    })
from flask import render_template

# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("[API] Loading model and graph …")
    load_everything()
    print("[API] Starting Flask server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)

