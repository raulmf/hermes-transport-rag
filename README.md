# Railway search with local RAG and Ollama

Ask questions in Spanish about railway segments. The CLI shows the source rows
before generating an answer. You can inspect retrieval without running an LLM.

## Quick start

Use Python 3.12 from the repository root on the develop branch.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python rag_ferrocarriles.py --retrieve-only -q "¿Cuál es la longitud del tramo entre Olloniego y Ablaña?"
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. The shipped
CSV is sufficient for this example. Expect row 756 with Longitud=3743.0.
Row numbers are zero-based CSV positions and can change after a data refresh.

For generation, install [Ollama](https://ollama.com/download), start the app
or run `ollama serve` in another terminal, then run

```bash
ollama pull llama3.2
python rag_ferrocarriles.py --no-stream -q "¿Cuál es la longitud del tramo entre Olloniego y Ablaña?"
```

Check the answer against the source row. A model can misquote values or invent
citations. Omit -q for interactive use or pass -f questions.txt for one UTF-8
question per line. Use -k to change the result limit (default 2) and -m to
select an installed model. OLLAMA_HOST defaults to http://127.0.0.1:11434.
A remote host receives the question and retrieved data. Keep it local for
private use. Model downloads require internet access on first use.

## Retrieval

- Match complete station names after folding case, accents and punctuation.
  Longer names take precedence. Two recognized names select a direct segment.
  Reverse matches are labeled and retain their actual direction. Multiple
  matching rows stay in CSV order up to the result limit.
- One station narrows the candidate set. When ranking is needed, FAISS
  orders candidates by embedding distance. With no recognized stations,
  general questions use semantic search across the dataset.
- Explicit pairs without a direct match and queries with more than two
  recognized names return no context. Unknown names can still fall through
  to approximate search in free-form questions. This does not plan journeys,
  calculate network totals or guarantee that a semantic match is relevant.

The default semantic path uses all-MiniLM-L6-v2 and the first 384 dimensions
of the existing 388-dimensional FAISS index. The last four numeric fields
previously favored small values when a query had no measurements.
Use the supplied index and row mapping with their matching CSV. Running
`python createFAISSIndex.py` regenerates and overwrites the derived files
from ferrocarriles.csv. Only load trusted local indexes.

Use `--multilingual` to try paraphrase-multilingual-MiniLM-L12-v2 instead.
It embeds short route descriptions in memory on the first semantic query of
each run. It leaves the saved index unchanged. This option is experimental.

## Reproduce the checks

```bash
python -m unittest discover
python evaluate.py
```

The unit tests mock Ollama. The evaluation generates Spanish questions from
unique ordered origin/destination pairs, using the CSV row as ground truth.

| Question set | Correct first result | Correct within first two |
| --- | ---: | ---: |
| 30 pairs sampled with seed 42 | 30/30 | 30/30 |
| All unique pairs | 1142/1142 | 1142/1142 |
| Same pairs with normalized names and alternate phrasing | 1142/1142 | 1142/1142 |

These are structured lookup regression checks on the bundled data. They do
not measure unseen wording, semantic ranking, multilingual quality or generated
answer accuracy. For a live smoke test, run the Ollama example above with and
without --no-stream and check that the answer cites fila=756 and reports 3743.

## Reading the code

Start with [the query CLI](rag_ferrocarriles.py). Follow a question from
`main` to `RailwaySearch.search`, then to `context_for` and optionally
`generate`. For example, “entre Olloniego y Ablaña” resolves directly to
a CSV row. A question about “tramos ferroviarios en servicio” can reach
the semantic index. The latter ranks similar descriptions and cannot
guarantee a complete list of all matching segments.

[The index builder](createFAISSIndex.py) explains how the CSV and vector
positions stay aligned. [The offline tests](test_railway.py) illustrate
ambiguous names, reversed routes and interrupted responses.
[The benchmark](evaluate.py) measures retrieval against the source CSV.

To isolate a local server problem, run [the prompt example](test1_ollama.py)
or [the chat example](test2_ollama.py). Both use the fixed localhost address
and llama3.2 independently of the CLI environment settings. Neither sends
railway records.
