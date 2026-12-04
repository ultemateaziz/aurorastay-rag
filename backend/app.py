import os
from pathlib import Path

from flask import Flask, jsonify, request

from rag_utils import load_vector_db, rag_pipeline

app = Flask(__name__)
db = load_vector_db(Path("faiss_index"))


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    result = rag_pipeline(db, question)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    app.run(host="0.0.0.0", port=port)
