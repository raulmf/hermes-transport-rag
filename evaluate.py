"""Offline endpoint benchmark. No Ollama or model downloads."""
import numpy as np
import pandas as pd

from rag_ferrocarriles import DF_PATH, RailwaySearch, normalize


def evaluate():
    df = pd.read_csv(DF_PATH)
    search = RailwaySearch(df)
    counts = df.groupby(["Origen", "Destino"]).size()
    unique = [j for j, r in df.iterrows() if counts.get((r.Origen, r.Destino)) == 1]
    sample = np.random.default_rng(42).choice(unique, 30, replace=False)
    for label, rows, template in [
        ("seed42", sample, "¿Cuál es la longitud del tramo entre {} y {}?"),
        ("all", unique, "¿Cuál es la longitud del tramo entre {} y {}?"),
        ("normalized", unique, "desde {} hasta {}"),
    ]:
        first = top2 = 0
        for j in rows:
            a, b = df.loc[j, ["Origen", "Destino"]]
            question = template.format(a, b)
            if label == "normalized":
                question = normalize(question)
            hits = [h["row"] for h in search.search(question)]
            first += int(hits[:1] == [j])
            top2 += int(j in hits)
        print(f"{label}: top1={first}/{len(rows)} top2={top2}/{len(rows)}")


if __name__ == "__main__":
    evaluate()
