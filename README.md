# Fast answers from HERMES transport data

[HERMES](https://mapas.fomento.gob.es/VisorHermes/?locale=es) is a public geographic information system (GIS) from Spain’s [Ministry of Transport and Sustainable Mobility](https://transportes.gob.es/movilidad-sostenible). It brings together data on roads, railways, ports, airports and terminals across Spain. The viewer offers [more than 150 thematic maps and over 300 searchable attributes](https://es.linkedin.com/posts/transportesgob_hermes-mapas-tr%C3%A1fico-activity-7184141663659778048-LAsP), covering topics from traffic volumes to infrastructure ownership.

## Two ways to find a railway segment in HERMES

> **¿Quién figura como titular del tramo entre Olloniego y Ablaña?**
>
> Who is listed as the owner of the railway segment from Olloniego to Ablaña?

HERMES lets you explore the map or search railway records directly with **Consultas y filtros** (Queries and filters). The same question illustrates how each approach works.

<table>
  <tr>
    <th>Explore the map</th>
    <th>Query the railway layer</th>
  </tr>
  <tr>
    <td width="64%" valign="top">
      <a href="docs/images/hermes-olloniego-search.jpg"><img src="docs/images/hermes-olloniego-search.jpg" alt="HERMES place search for Olloniego with passenger terminal and location suggestions"></a><br>
      <a href="docs/images/hermes-olloniego-ablana.jpg"><img src="docs/images/hermes-olloniego-ablana.jpg" alt="Selected Olloniego–Ablaña railway segment with ADIF in the Titular field"></a>
    </td>
    <td width="36%" valign="top">
      <a href="docs/images/hermes-consultas-y-filtros.png"><img src="docs/images/hermes-consultas-y-filtros.png" alt="HERMES Consultas y filtros panel for Ferrocarriles with segment codes, origin, destination, use and owner filters"></a>
    </td>
  </tr>
  <tr>
    <td valign="top">Search for <strong>Olloniego</strong>, select the railway line near the station and check the endpoints. The segment record lists <strong>ADIF</strong> under <code>Titular</code>.</td>
    <td valign="top">In <strong>Ferrocarriles</strong>, choose Olloniego under <em>Origen del tramo</em> and Ablaña under <em>Destino del tramo</em>. Select <strong>Aplicar</strong> to see matching records.</td>
  </tr>
</table>

*Select any screenshot to enlarge it. All three show the [public HERMES viewer](https://mapas.fomento.gob.es/VisorHermes/?locale=es).*

## Why test retrieval-augmented generation (RAG)?

The filters are useful when you know which layer and fields to use. This initial feasibility study asks whether an analyst can instead describe the route in Spanish, get an answer and verify it against the source record. The prototype uses a local snapshot of **1,182 railway records** and runs independently of the live viewer.

A direct lookup already answers the example above. Row `756` in the snapshot matches both the segment code `061320020` and the owner **ADIF** shown in HERMES. The harder case is a question that leaves out an endpoint or describes a route in other words. The prototype uses FAISS to rank candidate records when needed and can ask Ollama to explain them in Spanish. The analyst can inspect the source rows behind the answer.

The [benchmarks](#how-fast-is-an-exact-lookup) measure speed and accuracy for known station pairs. Semantic relevance and generated answer accuracy still need evaluation.

## Prototype architecture

The [Python CLI](rag_ferrocarriles.py) selects evidence before it calls a language model. For the Olloniego–Ablaña question, it finds the segment directly. You can inspect the matching row without running FAISS or Ollama.

```mermaid
flowchart TD
    Q["Spanish question"] --> R{"Station match?"}
    CSV[("Local railway CSV")] --> R
    R -->|Known pair| A["Direct or reverse lookup"]
    R -->|One station| B["Filter by station"]
    R -->|Free text| C["Rank with MiniLM and FAISS"]
    A --> E["Show row references"]
    B -->|Up to k rows| E
    B -->|More than k rows| C
    C --> E
    E -->|Retrieval only| V["Display source fields"]
    E -->|Default| L["Ollama reads the question and selected rows"]
    L --> S["Spanish answer"]

    classDef source fill:#e6f4f1,stroke:#167464,color:#0d433a
    classDef search fill:#eaf1ff,stroke:#43649d,color:#1a335f
    classDef output fill:#fff3dc,stroke:#aa6c16,color:#613600
    class Q,CSV source
    class R,A,B,C,E search
    class V,L,S output
```

- **Station matching.** The CLI normalizes case, accents and punctuation, preferring longer names. If only the reverse segment exists, it labels the match `reverse` and keeps the direction recorded in the CSV.
- **Semantic ranking.** The result limit `k` defaults to 2. When one station has more than `k` matching rows, MiniLM encodes the question and FAISS ranks the records by similarity. The CLI keeps only matches for that station. Free-text searches without recognized stations can use the full index.
- **Answer generation.** The CLI prints row numbers and retrieval methods. With `--retrieve-only`, it displays the source fields and stops. Otherwise, it sends the question and selected evidence to Ollama. If retrieval returns no rows, the CLI reports the missing match and skips generation.

## Try it without an LLM

From the repository root on `develop`, use Python 3.12. This exact lookup needs only the base Python dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 "requests>=2.32.4,<3"
python rag_ferrocarriles.py --retrieve-only -q "¿Quién figura como titular del tramo entre Olloniego y Ablaña?"
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The output below is abbreviated. Retrieval mode prints evidence, including the field that answers the question.

```text
Fuentes: fila=756 (direct)
fila=756 | Origen=OLLONIEGO | Destino=ABLAÑA | Longitud=3743.0 | …
… Titular: ADIF; TENT: NO; …
```

For several questions, keep the index of station names in memory by starting one interactive session.

```bash
python rag_ferrocarriles.py --retrieve-only
```

Try `¿Cuál es la longitud del tramo entre Olloniego y Ablaña?` and `¿A qué eje pertenece el tramo entre Olloniego y Ablaña?`. Check `Longitud` and `Nombre_eje` in the same source record. The row number is a zero-based position in this snapshot and can change after a data refresh.

## Enable semantic search and local generation

Install the full dependencies for semantic queries, the index builder and the offline test suite.

```bash
python -m pip install -r requirements.txt
```

For generation, install [Ollama](https://ollama.com/download) and start the app or run `ollama serve` in a separate terminal.

```bash
ollama pull llama3.2
python rag_ferrocarriles.py --no-stream -q "¿Quién figura como titular del tramo entre Olloniego y Ablaña?"
```

Check that the answer identifies ADIF and cites `fila=756`. A generated explanation can misquote values or invent citations. Use the retrieval-only command above to inspect the supplied fields.

- Omit `-q` for interactive use. Use `-f questions.txt` for one UTF-8 question per line. Batch mode prints each question.
- Use `-k` to change the result limit (default 2) or `-m` to select an installed model.
- `OLLAMA_HOST` defaults to `http://127.0.0.1:11434`. A remote host receives the question and retrieved data. Keep it local for private use. Model downloads require internet access on first use.

## How fast is an exact lookup?

These local measurements used the retrieval code at [revision e90eb5a](https://github.com/raulmf/ollama/tree/e90eb5a1e77adfb1e9c73c87a1f14cd5999b8f7b). They cover direct lookup and evidence formatting only. Model inference, semantic ranking and live data access are outside these measurements.

| Measurement | Trials | Median | 95th percentile |
| --- | ---: | ---: | ---: |
| In memory, after loading the CSV and station index | 3,426 | 0.073 ms | 0.094 ms |
| New CLI process for the Olloniego–Ablaña example, including imports and output capture | 10 | 1.36 s | 1.68 s |

The in-memory test shuffled the 1,142 unique ordered station pairs three times. The CLI test used the same example on each launch. These results describe one Windows machine with an Intel x64 CPU, Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3. The ten launches provide an indicative startup cost. For repeated lookups, reuse an interactive session.

## Reproduce the checks

```bash
python -m unittest discover
python evaluate.py
python measure_retrieval.py
```

The [nine unit tests](test_railway.py) cover retrieval behavior and mocked Ollama responses. The [evaluation](evaluate.py) uses the expected CSV position for each unique ordered station pair. The [timing script](measure_retrieval.py) checks that the retrieved record is correct before reporting timings.

| Structured lookup set | Expected row ranked first |
| --- | ---: |
| Seed 42 sample | 30/30 |
| All unique ordered pairs | 1,142/1,142 |
| Same pairs with normalized names and alternate phrasing | 1,142/1,142 |

Both full sets exercise direct matching. Semantic relevance, robustness to unfamiliar wording and generated answer accuracy still need dedicated evaluation.

## Data and limitations

The Ministry’s [HERMES railway layer](https://mapas.fomento.gob.es/arcgis3/rest/services/Hermes/0_FERROCARRILES_3B/MapServer/0) documents corresponding attributes such as `Origen`, `Destino`, `Longitud`, `Titular` and TEN-T classifications. The original export endpoint, extraction date, measurement conventions and redistribution terms for this particular snapshot remain unverified. Check the source field definitions before converting lengths or interpreting `Shape__Length`.

- Twenty ordered pairs have two records with different lengths. The CLI returns matches in CSV order up to the result limit. Inspect both before choosing a value.
- Some incomplete requests return no evidence. Others, including `de Olloniego a Atlantis`, can return records for the known endpoint alone. Check that the endpoints match the question.
- Nearest-neighbor results can be irrelevant. The prototype does not plan journeys, compute network totals or provide live service updates.
- The [index builder](createFAISSIndex.py) regenerates and overwrites derived files from `ferrocarriles.csv`. Use trusted indexes and keep the index, row mapping and ordered CSV from the same build. A reordered CSV can invalidate citations.
- The default semantic path uses `all-MiniLM-L6-v2` and the 384 text dimensions from the 388-dimensional stored FAISS index. The four numeric dimensions are excluded because free-text queries lack corresponding measurements. The experimental `--multilingual` path embeds shorter route descriptions in memory with `paraphrase-multilingual-MiniLM-L12-v2` and leaves the saved index unchanged.

For troubleshooting, [the prompt example](test1_ollama.py) and [the chat example](test2_ollama.py) contact the fixed localhost address with `llama3.2` and send no railway records.
