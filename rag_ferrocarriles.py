#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG local con FAISS + Ollama sobre ferrocarriles.csv
"""

from collections import defaultdict
from functools import cached_property
import re
import unicodedata
import os
import json
import numpy as np
import pandas as pd
import requests
import argparse

# -------------------------
# Configuración por defecto
# -------------------------
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX", "ferrocarriles_faiss.index")
DF_PATH = os.getenv("DF_PATH", "ferrocarriles_full.csv")
ROW_IDS_PATH = os.getenv("ROW_IDS_PATH", "row_indices.npy")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_CHAT_URL = f"{OLLAMA_HOST}/api/chat"

DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TOP_K_DEFAULT = int(os.getenv("TOP_K", "2"))
MAX_CHARS_PER_DOC = int(os.getenv("MAX_DOC_CHARS", "400"))

OLLAMA_OPTIONS = {
    "temperature": 0.0,
    # Limita tokens de salida para que no se bloquee por respuestas demasiado largas
    "num_predict": 128,
}



def normalize(value):
    decomposed = unicodedata.normalize("NFKD", str(value).casefold())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", plain))


class RailwaySearch:
    """Resolve named endpoints first. Rank less specific queries by text similarity."""

    def __init__(self, df, multilingual=False):
        self.df = df.reset_index(drop=True)
        self.multilingual = multilingual
        self.pairs = defaultdict(list)
        self.stations = defaultdict(set)
        self.names = defaultdict(list)
        for row, (origin, destination) in enumerate(zip(df.Origen, df.Destino)):
            a, b = normalize(origin), normalize(destination)
            self.pairs[a, b].append(row)
            for name in (a, b):
                if name and name not in self.stations:
                    self.names[name.split()[0]].append(name.split())
                self.stations[name].add(row)
        for choices in self.names.values():
            choices.sort(key=len, reverse=True)

    def mentions(self, question):
        words = normalize(question).split()
        found = []
        pos = 0
        while pos < len(words):
            for tokens in self.names.get(words[pos], ()):
                if words[pos:pos + len(tokens)] == tokens:
                    found.append(" ".join(tokens))
                    pos += len(tokens)
                    break
            else:
                pos += 1
        return found

    @cached_property
    def semantic(self):
        import faiss
        from sentence_transformers import SentenceTransformer

        if self.multilingual:
            model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            docs = [f"{r.Origen} a {r.Destino}. {r.Nombre_eje}. {r.Estado}"
                    for r in self.df.itertuples()]
            vectors = model.encode(docs, normalize_embeddings=True)
            rows = np.arange(len(self.df))
        else:
            saved = faiss.read_index(FAISS_INDEX_PATH)
            rows = np.load(ROW_IDS_PATH, allow_pickle=False)
            if (saved.d != 388 or saved.ntotal != len(self.df)
                    or not np.array_equal(np.sort(rows), np.arange(len(self.df)))):
                raise ValueError("Índice incompatible. Ejecuta createFAISSIndex.py")
            # A text question has no numeric PK or length. Zero padding biased
            # distance toward short segments, so search only the text subspace.
            vectors = saved.reconstruct_n(0, saved.ntotal)[:, :384].copy()
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        return model, index, rows

    def search(self, question, k=2):
        if k < 1:
            raise ValueError("k debe ser positivo")
        names = self.mentions(question)
        if len(names) == 2:
            a, b = names
            direct = self.pairs.get((a, b))
            matches = direct or self.pairs.get((b, a), [])
            return [self.record(i, "direct" if direct else "reverse") for i in matches[:k]]
        if len(names) > 2 or not normalize(question):
            return []
        # Do not silently substitute another segment for a missing endpoint.
        if re.search(r"\b(entre .+ y|desde .+ hasta) ", normalize(question)):
            return []
        allowed = self.stations[names[0]] if names else None
        if allowed and len(allowed) <= k:
            return [self.record(i, "station") for i in sorted(allowed)]
        model, index, rows = self.semantic
        query = model.encode([question], normalize_embeddings=True)
        _, indices = index.search(query, index.ntotal if allowed else min(k, index.ntotal))
        ranked = [int(rows[j]) for j in indices[0] if j >= 0]
        if allowed:
            ranked = [i for i in ranked if i in allowed]
        return [self.record(i, "hybrid" if allowed else "semantic") for i in ranked[:k]]

    def record(self, i, method):
        attrs = self.df.iloc[i].to_dict()
        return dict(row=i, method=method, attrs=attrs)


def context_for(results):
    blocks = []
    for hit in results:
        attrs = hit["attrs"]
        header = " | ".join(f"{key}={attrs[key]}" for key in
                            ("Origen", "Destino", "Longitud", "PK_inicio", "PK_fin", "Shape__Length"))
        extra = "; ".join(f"{k}: {v}" for k, v in attrs.items() if pd.notna(v))
        blocks.append(f"fila={hit['row']} | {header}\n{extra[:MAX_CHARS_PER_DOC]}")
    return "\n\n".join(blocks)


def generate(context, question, model, stream):
    payload = dict(model=model, stream=stream, options=OLLAMA_OPTIONS, messages=[
        {"role": "system", "content": (
            "Usa solo los datos del contexto ferroviario. Cita fila=... para cada dato. "
            "Respeta el sentido Origen-Destino. Si faltan datos o el tramo no coincide, "
            "responde: No tengo datos suficientes en el contexto.")},
        {"role": "user", "content": f"CONTEXTO:\n{context}\n\nPREGUNTA:\n{question}"}
    ])
    with requests.post(OLLAMA_CHAT_URL, json=payload, stream=stream, timeout=(10, 600)) as resp:
        resp.raise_for_status()
        if not stream:
            yield resp.json()["message"]["content"]
            return
        for line in resp.iter_lines():
            if not line:
                continue
            obj = json.loads(line)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            yield obj.get("message", {}).get("content", "")
            if obj.get("done"):
                return
        raise RuntimeError("Respuesta incompleta de Ollama")


def questions(args):
    if args.question is not None:
        yield args.question
    elif args.file:
        with open(args.file, encoding="utf-8") as source:
            yield from source
    else:
        while True:
            try:
                yield input("Pregunta (Ctrl+D para salir): ")
            except (EOFError, KeyboardInterrupt):
                return


def main():
    parser = argparse.ArgumentParser(description="Consulta de tramos ferroviarios")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-q", "--question")
    source.add_argument("-f", "--file")
    parser.add_argument("-k", "--top_k", type=int, default=TOP_K_DEFAULT)
    parser.add_argument("-m", "--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true", help="Mostrar fuentes sin usar Ollama")
    parser.add_argument("--multilingual", action="store_true", help="Crear índice multilingüe en memoria")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("k debe ser positivo")
    search = RailwaySearch(pd.read_csv(DF_PATH), args.multilingual)
    for line in questions(args):
        question = line.strip()
        if not question:
            continue
        if args.file:
            print(question)
        hits = search.search(question, args.top_k)
        if not hits:
            print("No se encontró un tramo directo inequívoco. Comprueba los nombres.")
            continue
        context = context_for(hits)
        print("Fuentes:", ", ".join(f"fila={h['row']} ({h['method']})" for h in hits))
        if args.retrieve_only:
            print(context)
            continue
        try:
            for token in generate(context, question, args.model, not args.no_stream):
                print(token, end="", flush=True)
            print()
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            parser.exit(1, f"Error de Ollama: {exc}. Comprueba ollama serve y ollama list.\n")


if __name__ == "__main__":
    main()
