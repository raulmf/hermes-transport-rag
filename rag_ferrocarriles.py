
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG local con FAISS + Ollama sobre ferrocarriles.csv
"""

import os
import sys
import json
import faiss
import time
import numpy as np
import pandas as pd
import requests
import argparse
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer

# -------------------------
# Configuración por defecto
# -------------------------
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX", "ferrocarriles_faiss.index")
TEXTS_PATH = os.getenv("TEXTS_PATH", "texts.npy")
DF_PATH = os.getenv("DF_PATH", "ferrocarriles_full.csv")
ROW_IDS_PATH = os.getenv("ROW_IDS_PATH", "row_indices.npy")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_HOST}/api/chat"

DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TOP_K_DEFAULT = int(os.getenv("TOP_K", "2"))
MAX_CHARS_PER_DOC = int(os.getenv("MAX_DOC_CHARS", "400"))  # <-- ¡en una sola línea!

OLLAMA_OPTIONS = {
    "temperature": 0.0,
    # Limita tokens de salida para que no se bloquee por respuestas demasiado largas
    "num_predict": 128,
}

# -------------------------
# Utilidades
# -------------------------
def load_resources():
    for path, desc in [
        (FAISS_INDEX_PATH, "índice FAISS"),
        (TEXTS_PATH, "texts.npy"),
        (DF_PATH, "CSV"),
        (ROW_IDS_PATH, "row_indices.npy"),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"No se encuentra {desc}: {path}")

    print("⚙️  Cargando índice FAISS y datos...")
    index = faiss.read_index(FAISS_INDEX_PATH)
    texts = np.load(TEXTS_PATH, allow_pickle=True)
    df = pd.read_csv(DF_PATH)
    row_ids = np.load(ROW_IDS_PATH)
    return index, texts, df, row_ids

def build_embedder():
    print("🧠 Cargando SentenceTransformer (all-MiniLM-L6-v2)...")
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed_query_with_padding(embedder, query: str) -> np.ndarray:
    # 384D del texto + 4 ceros para alinear con el índice (388D)
    vec = embedder.encode([query], convert_to_numpy=True).astype("float32")[0]
    padded = np.hstack([vec, np.zeros(4, dtype=np.float32)])
    return padded.reshape(1, -1)  # (1, 388)

# -------------------------
# Recuperación Top-K
# -------------------------
def retrieve(index, row_ids, texts, df, query_vec: np.ndarray, k: int) -> List[Dict[str, Any]]:
    D, I = index.search(query_vec, k)
    results = []
    for rank, idx in enumerate(I[0]):
        if idx == -1:
            continue
        row = int(row_ids[idx]) if row_ids is not None else idx
        rec = {
            "rank": rank + 1,
            "row": row,
            "distance": float(D[0][rank]),
            "text": str(texts[idx])[:MAX_CHARS_PER_DOC],
            "attrs": df.iloc[row].to_dict(),
        }
        results.append(rec)
    return results

def build_context_snippet(results: List[Dict[str, Any]]) -> str:
    blocks = []
    for r in results:
        a = r["attrs"]
        header = (
            f"[#{r['rank']}] fila={r['row']} | "
            f"PK_inicio={a.get('PK_inicio')} | PK_fin={a.get('PK_fin')} | "
            f"Longitud={a.get('Longitud')} | Shape__Length={a.get('Shape__Length')}"
        )
        blocks.append(header)
        blocks.append("Texto:")
        blocks.append(r["text"])
        blocks.append("-" * 80)
    return "\n".join(blocks)

# -------------------------
# Llamada a Ollama /api/chat (STREAMING)
# -------------------------
def ask_ollama_stream(context: str, question: str, model: str) -> str:
    """
    Llama a /api/chat en modo streaming y va imprimiendo tokens.
    """
    payload = {
        "model": model or DEFAULT_OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Eres un asistente especializado en infraestructura ferroviaria. "
                    "Responde solo con la información del CONTEXTO. "
                    "Si no está en el contexto, responde: 'No tengo datos suficientes en el contexto'. "
                    "Cita los ID de fila (fila=...)."
                ),
            },
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
            }
        ],
        "stream": True,
        "options": OLLAMA_OPTIONS,
    }

    with requests.post(
        OLLAMA_CHAT_URL,
        json=payload,
        stream=True,
        timeout=(10, 600)  # 10s conectar, 600s leer
    ) as resp:
        resp.raise_for_status()
        answer_parts = []
        for raw in resp.iter_lines():
            if not raw:
                continue
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            msg = obj.get("message", {})
            content = msg.get("content", "")
            if content:
                print(content, end="", flush=True)  # imprime token a token
                answer_parts.append(content)
            if obj.get("done"):
                break

    print()  # salto de línea final
    return "".join(answer_parts).strip()

# -------------------------
# Orquestación RAG
# -------------------------
def rag_query(embedder, index, row_ids, texts, df, question: str, k: int, model: str, stream: bool = True):
    qvec = embed_query_with_padding(embedder, question)
    results = retrieve(index, row_ids, texts, df, qvec, k)
    context = build_context_snippet(results)
    # Debug de tamaño de contexto (útil para tunear TOP_K / MAX_CHARS_PER_DOC)
    print(f"\n[DEBUG] Top-K={len(results)} | Context chars={len(context)}\n")
    if stream:
        answer = ask_ollama_stream(context, question, model=model)
    else:
        # Modo no-stream (si lo necesitas para alguna automatización)
        payload = {
            "model": model or DEFAULT_OLLAMA_MODEL,
            "messages": [
                {"role": "system",
                 "content":
                    "Eres un asistente especializado en infraestructura ferroviaria. "
                    "Responde solo con la información del CONTEXTO. "
                    "Si no está en el contexto, responde: 'No tengo datos suficientes en el contexto'. "
                    "Cita los ID de fila (fila=...)."},
                {"role": "user",
                 "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"}
            ],
            "stream": False,
            "options": OLLAMA_OPTIONS,
        }
        resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=(10, 600))
        resp.raise_for_status()
        answer = resp.json()["message"]["content"]
    return {"answer": answer, "results": results}

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="RAG local (FAISS + Ollama) sobre ferrocarriles")
    parser.add_argument("-m", "--model", default=DEFAULT_OLLAMA_MODEL,
                        help=f"Modelo de Ollama (por defecto {DEFAULT_OLLAMA_MODEL})")
    parser.add_argument("-k", "--top_k", type=int, default=TOP_K_DEFAULT,
                        help=f"Top-K vecinos (por defecto {TOP_K_DEFAULT})")
    parser.add_argument("-q", "--question", help="Pregunta única (modo no interactivo)")
    parser.add_argument("-f", "--file", help="TXT con una pregunta por línea (modo batch)")
    parser.add_argument("--no-stream", action="store_true", help="Desactiva streaming")
    args = parser.parse_args()

    # Ping a Ollama ANTES de cargar recursos pesados
    try:
        ping = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        ping.raise_for_status()
        print(f"✅ Ollama activo en {OLLAMA_HOST} (modelos listados)")
    except Exception as e:
        print(f"❌ No se pudo contactar con Ollama en {OLLAMA_HOST}: {e}")
        print("Asegúrate de ejecutar 'ollama serve' y tener un modelo con 'ollama pull'.")
        sys.exit(1)

    # Cargar recursos
    index, texts, df, row_ids = load_resources()
    embedder = build_embedder()

    # --- Modo batch ---
    if args.file:
        if not os.path.exists(args.file):
            print(f"❌ No existe el archivo: {args.file}")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as fh:
            for line in fh:
                q = line.strip()
                if not q:
                    continue
                print(f"\n=== PREGUNTA ===\n{q}\n")
                t0 = time.time()
                out = rag_query(embedder, index, row_ids, texts, df,
                                q, k=args.top_k, model=args.model, stream=not args.no_stream)
                dt = time.time() - t0
                print("\n=== RESPUESTA ===\n")
                print(out["answer"])
                print("\n=== FRAGMENTOS CITADOS (Top-K) ===")
                for r in out["results"]:
                    print(f"#{r['rank']} fila={r['row']} dist={r['distance']:.4f}")
                print(f"\n⏱️ Tiempo total: {dt:.2f}s\n" + "="*80)
        return

    # --- Modo no interactivo (una pregunta) ---
    if args.question:
        print(f"\n=== PREGUNTA ===\n{args.question}\n")
        t0 = time.time()
        out = rag_query(embedder, index, row_ids, texts, df,
                        args.question, k=args.top_k, model=args.model, stream=not args.no_stream)
        dt = time.time() - t0
        print("\n=== RESPUESTA ===\n")
        print(out["answer"])
        print("\n=== FRAGMENTOS CITADOS (Top-K) ===")
        for r in out["results"]:
            print(f"#{r['rank']} fila={r['row']} dist={r['distance']:.4f}")
        print(f"\n⏱️ Tiempo total: {dt:.2f}s")
        return

    # --- Modo interactivo ---
    print(f"🟢 Listo (modelo: {args.model}). Escribe tu pregunta (CTRL+C para salir):")
    try:
        while True:
            q = input("\n> ").strip()
            if not q:
                continue
            t0 = time.time()
            out = rag_query(embedder, index, row_ids, texts, df,
                            q, k=args.top_k, model=args.model, stream=not args.no_stream)
            dt = time.time() - t0
            print("\n=== RESPUESTA ===\n")
            print(out["answer"])
            print("\n=== FRAGMENTOS CITADOS (Top-K) ===")
            for r in out["results"]:
                print(f"#{r['rank']} fila={r['row']} dist={r['distance']:.4f}")
            print(f"\n⏱️ Tiempo total: {dt:.2f}s")
    except KeyboardInterrupt:
        print("\nSaliendo del programa.")
        sys.exit(0)



if __name__ == "__main__":
    main()
