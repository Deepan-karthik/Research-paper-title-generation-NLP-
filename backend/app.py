"""
app.py  –  Flask backend for the Scientific Paper Title Generator
Run with:  python app.py
"""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS

from inference import load_model, generate_title
from pdf_utils import get_abstract_from_pdf

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH     = os.environ.get("MODEL_PATH",     "models/best_model.pt")
VOCAB_DIR      = os.environ.get("VOCAB_DIR",      "models/")
SCIBERT_PATH   = os.environ.get("SCIBERT_PATH",   "C:/scibert/")

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, origins=["http://localhost:5173", "http://localhost:3000"])

# ── Load model once at startup ─────────────────────────────────────────────────
print("\n[startup] Loading model…")
try:
    model, tgt_vocab, tokenizer, device = load_model(
        model_path       = MODEL_PATH,
        vocab_dir        = VOCAB_DIR,
        scibert_local_path = SCIBERT_PATH,
    )
    model_loaded = True
    print("[startup] Model ready.\n")
except Exception as e:
    print(f"[startup] ERROR loading model: {e}")
    model_loaded = False
    model, tgt_vocab, tokenizer, device = None, None, None, "cpu"


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if model_loaded else "error",
        "model_loaded": model_loaded,
        "device": str(device)
    })


@app.route("/generate", methods=["POST"])
def generate():
    """
    Body (JSON):
        { "abstract": "...", "beam_width": 5, "max_len": 20 }
    Returns:
        { "title": "...", "domain": "NLP|ML" }
    """
    if not model_loaded:
        return jsonify({"error": "Model failed to load at startup. Check server logs."}), 503

    data = request.get_json(force=True)
    abstract = (data.get("abstract") or "").strip()

    if not abstract:
        return jsonify({"error": "abstract is required"}), 400
    if len(abstract.split()) < 30:
        return jsonify({"error": "Abstract is too short (minimum 30 words)"}), 400

    beam_width = int(data.get("beam_width", 5))
    max_len    = int(data.get("max_len",    20))

    try:
        title, domain = generate_title(
            abstract    = abstract,
            model       = model,
            tgt_vocab   = tgt_vocab,
            tokenizer   = tokenizer,
            device      = device,
            max_src_len = 256,
            beam_width  = beam_width,
        )
        return jsonify({"title": title, "domain": domain})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/extract-abstract", methods=["POST"])
def extract_abstract():
    """
    Multipart form upload: field name = 'pdf'
    Returns:
        { "abstract": "..." }
    """
    if "pdf" not in request.files:
        return jsonify({"error": "No file uploaded (field name: pdf)"}), 400

    pdf_file = request.files["pdf"]
    if not pdf_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are accepted"}), 400

    abstract, error = get_abstract_from_pdf(pdf_file)
    if error:
        return jsonify({"error": error}), 422

    return jsonify({"abstract": abstract})


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
