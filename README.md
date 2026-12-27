# Fast answers from HERMES transport data

[HERMES](https://mapas.fomento.gob.es/VisorHermes/?locale=es) is a public geographic information system (GIS) from Spain’s [Ministry of Transport and Sustainable Mobility](https://transportes.gob.es/movilidad-sostenible). It brings together data on roads, railways, ports, airports and terminals across Spain. The viewer offers [more than 150 thematic maps and over 300 searchable attributes](https://es.linkedin.com/posts/transportesgob_hermes-mapas-tr%C3%A1fico-activity-7184141663659778048-LAsP), covering topics from traffic volumes to infrastructure ownership.

This **feasibility study** asks whether an analyst can get a verifiable answer in Spanish without knowing which map layer or field to search. The prototype runs independently of the live viewer on a local snapshot of **1,182 railway records**.

[Follow a question through the code](#prototype-architecture) · [Run the example](#run-the-example) · [See the results](#what-the-tests-measure)

## Two ways to find a railway segment in HERMES

> **¿Quién figura como titular del tramo entre Olloniego y Ablaña?**
>
> Who is listed as the owner of the railway segment from Olloniego to Ablaña?

HERMES lets you explore the map or search railway records directly with **Consultas y filtros** (Queries and filters).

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

## Prototype architecture

**Python finds the railway records. The language model can then explain them in Spanish.** This is retrieval-augmented generation (RAG). The model receives the evidence with each question, so it can answer without having learned the railway data during training.

### 1. Prepare the railway records

When the snapshot changes, the [index builder](createFAISSIndex.py) reads `ferrocarriles.csv` with pandas. It prepares a table for exact lookups and turns each row into a text description for similarity search. One description includes the following fields.

```text
Origen: OLLONIEGO; Destino: ABLAÑA; … Titular: ADIF
```

**MiniLM** converts the description into an *embedding*, a list of 384 numbers representing the text. Similar descriptions tend to have nearby embeddings. At search time, MiniLM can encode a question the same way. **FAISS** searches an index of the record vectors to find those closest to the question vector. A separate mapping connects each vector to its source row.

<details>
<summary>Index format, rebuilds and the multilingual experiment</summary>

- The repository includes the prepared files. Running `python createFAISSIndex.py` overwrites them. The script also runs on import.
- Keep `ferrocarriles_full.csv`, `ferrocarriles_faiss.index` and `row_indices.npy` from the same build. A reordered CSV can invalidate citations even if the row count is unchanged. Load only trusted indexes.
- Each stored vector has 388 values, including 384 text features from `all-MiniLM-L6-v2` and four scaled measurements. At query time the default search uses only the 384 text features. Filling missing measurements with zeros would favor shorter segments and smaller values.
- The experimental `--multilingual` option builds a temporary index from shorter descriptions with `paraphrase-multilingual-MiniLM-L12-v2`. It changes both the model and the text being compared, leaving the saved files intact.

</details>

### 2. Retrieve evidence for a question

For the ownership question, the [Python application](rag_ferrocarriles.py) recognizes **Olloniego** and **Ablaña** and looks up the ordered pair. The match is row `756` (counting from zero), with segment code `061320020` and `Titular = ADIF`. This lookup skips embeddings and FAISS.

The design combines exact matching and semantic search in a **hybrid RAG** workflow. Python follows fixed rules to choose a search method. Ollama never selects tools or plans the search. In the diagram, `k` is the maximum number of results, which defaults to two.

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

| Example input | How the application selects evidence |
| --- | --- |
| `De Ablaña a Olloniego` | **Reverse lookup.** Only the opposite direction exists. The result is labeled `reverse` and retains the stored direction. |
| `¿Qué tramos pasan por Olloniego?` | **Station lookup.** Two rows mention Olloniego. Both fit within the limit. |
| `¿Qué tramos pasan por Ablaña?` | **Hybrid search.** Five rows mention Ablaña. Python takes the FAISS ranking and keeps the two highest-ranked records that mention that station. |
| `¿Qué tramos pertenecen al corredor mediterráneo?` | **Semantic search.** With no recognized stations, FAISS searches across the full index. The two nearest records cannot establish a complete corridor inventory. |

The matcher ignores case, accents and punctuation and prefers longer station names. When retrieval returns no rows, the application reports the missing match and skips generation.

### 3. Give the model the evidence

With `--retrieve-only`, the application prints source fields and stops. Otherwise it prints the row references and sends the question, instructions and selected fields to **Ollama**, which runs **Llama 3.2** by default. Adding the evidence to the prompt is the augmentation step.

Here is a simplified version of the prompt for the opening question.

```text
Usa solo los datos del contexto. Cita la fila y respeta el sentido del tramo.
Si faltan datos, indica que el contexto es insuficiente.

CONTEXTO
fila=756 | Origen=OLLONIEGO | Destino=ABLAÑA | Titular=ADIF

PREGUNTA
¿Quién figura como titular del tramo entre Olloniego y Ablaña?
```

An example of the expected answer is *«El titular del tramo entre Olloniego y Ablaña es ADIF (fila=756)»*. The application asks the model to cite its sources but does not validate the generated text. Check the citation and the value against the retrieved row.

## Run the example

Use Python 3.12 from the repository root on `develop`. The exact lookup works with the bundled CSV and three Python packages.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 "requests>=2.32.4,<3"
python rag_ferrocarriles.py --retrieve-only -q "¿Quién figura como titular del tramo entre Olloniego y Ablaña?"
```

In Windows PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`. The abbreviated output shows the fields you can verify against the map.

```text
Fuentes: fila=756 (direct)
fila=756 | Origen=OLLONIEGO | Destino=ABLAÑA | Longitud=3743.0 | …
… Codigo_tramo: 061320020; … Titular: ADIF; …
```

### Compare retrieval and generation

1. Install the full dependencies for semantic queries, rebuilding the index and running the offline tests with `python -m pip install -r requirements.txt`.
2. Run `python rag_ferrocarriles.py --retrieve-only` for an interactive session. Try the station and corridor examples above. The first semantic query may download model weights.
3. For generation, install [Ollama](https://ollama.com/download), start the app or run `ollama serve` in another terminal, then run the following commands.

```bash
ollama pull llama3.2
python rag_ferrocarriles.py --no-stream -q "¿Quién figura como titular del tramo entre Olloniego y Ablaña?"
```

**Data handling.** `OLLAMA_HOST` defaults to `http://127.0.0.1:11434`. A remote host receives the question and selected records. Keep it local for private data. Batch mode (`-f questions.txt`) reads one UTF-8 question per line and prints each question.

Use `-k` to change the result limit or `-m` to select an installed model. The [prompt](test1_ollama.py) and [chat](test2_ollama.py) examples test localhost separately with `llama3.2` and send no railway records.

## What the tests measure

```bash
python -m unittest discover
python evaluate.py
python measure_retrieval.py
```

The [nine unit tests](test_railway.py) cover retrieval behavior and mocked Ollama responses. The [evaluation](evaluate.py) checks whether the expected CSV row ranks first for each unique ordered station pair.

| Structured lookup set | Expected row ranked first |
| --- | ---: |
| Seed 42 sample | 30/30 |
| All unique ordered pairs | 1,142/1,142 |
| Same pairs with normalized names and alternate phrasing | 1,142/1,142 |

Both full sets exercise direct matching. The tests do not measure semantic ranking, unfamiliar wording or the factual accuracy of generated answers.

### How fast is an exact lookup?

The [timing script](measure_retrieval.py) checks each selected row before reporting latency. These measurements cover direct lookup and evidence formatting at [revision e90eb5a](https://github.com/raulmf/ollama/tree/e90eb5a1e77adfb1e9c73c87a1f14cd5999b8f7b). They exclude semantic ranking and model inference.

| Measurement | Trials | Median | 95th percentile |
| --- | ---: | ---: | ---: |
| In memory, after loading the CSV and station index | 3,426 | 0.073 ms | 0.094 ms |
| New CLI process for the Olloniego–Ablaña example, including imports and output capture | 10 | 1.36 s | 1.68 s |

The in-memory test shuffled the 1,142 unique ordered station pairs three times. The CLI test used the same example on each launch. These results describe one Windows machine with an Intel x64 CPU, Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3. Use an interactive session to avoid paying the startup cost on every question.

## Data and limitations

The Ministry’s [HERMES railway layer](https://mapas.fomento.gob.es/arcgis3/rest/services/Hermes/0_FERROCARRILES_3B/MapServer/0) documents corresponding attributes such as `Origen`, `Destino`, `Longitud`, `Titular` and TEN-T classifications. The original export endpoint, extraction date, measurement conventions and redistribution terms for this particular snapshot remain unverified. Check the source field definitions before converting lengths or interpreting `Shape__Length`.

- Twenty ordered pairs have two records with different lengths. The CLI returns matches in CSV order up to the result limit. Inspect both before choosing a value.
- Some incomplete requests return no evidence. Others, including `de Olloniego a Atlantis`, can return records for the known endpoint alone. Check that the endpoints match the question.
- Similarity search can return weak matches. For a network total, query all relevant rows with a structured aggregation. For stations within a radius, use a spatial query on station geometries. Both tasks fall outside this prototype, as do journey planning and live service updates.
