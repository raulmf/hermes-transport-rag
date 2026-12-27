"""Time exact railway lookups from the repository root with the bundled CSV.
Measures retrieval only. No prompts are sent to any service.
"""
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from rag_ferrocarriles import DF_PATH, RailwaySearch, context_for


def summary(label, values):
    p50, p95 = np.percentile(values, [50, 95])
    print(f"{label} n={len(values)} median={p50:.3f} ms p95={p95:.3f} ms")


def main():
    print(platform.system(), platform.python_version(), platform.machine(), platform.processor())
    print("pandas", pd.__version__, "numpy", np.__version__)
    df = pd.read_csv(DF_PATH)
    search = RailwaySearch(df)
    sample = df[~df.duplicated(["Origen", "Destino"], keep=False)]
    template = "¿Cuál es la longitud del tramo entre {} y {}?"
    cases = [(idx, template.format(row.Origen, row.Destino))
             for idx, row in sample.iterrows()]
    # Verify that this benchmark will not need semantic search.
    for expected, q in cases:
        names = search.mentions(q)
        if len(names) != 2 or search.pairs.get(tuple(names)) != [expected]:
            raise RuntimeError(f"Outside the unambiguous exact lookup set at row {expected}")
    rng = random.Random(42)
    question = template.format("Olloniego", "Ablaña")
    if search.mentions(question) != ["olloniego", "ablana"] or not cases:
        raise RuntimeError("The benchmark requires the bundled railway data")
    context_for(search.search(question))
    timings = []
    for _ in range(3):
        rng.shuffle(cases)
        for expected, q in cases:
            start = time.perf_counter_ns()
            hits = search.search(q)
            evidence = context_for(hits)
            timings.append((time.perf_counter_ns() - start) / 1e6)
            if hits[0]["method"] != "direct" or hits[0]["row"] != expected or not evidence:
                raise RuntimeError("Unexpected result")
    summary("Loaded search and evidence formatting", timings)
    script = Path("rag_ferrocarriles.py")
    timings = []
    for _ in range(10):
        start = time.perf_counter_ns()
        process = subprocess.run([sys.executable, str(script), "--retrieve-only", "-q", question],
                                 check=True, stdout=subprocess.PIPE)
        timings.append((time.perf_counter_ns() - start) / 1e6)
        if b"fila=756 (direct)" not in process.stdout or b"Longitud=3743.0" not in process.stdout:
            raise RuntimeError("Unexpected CLI output")
    summary("Fresh CLI process, same example each time", timings)


if __name__ == "__main__":
    main()
