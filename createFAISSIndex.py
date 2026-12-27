"""Rebuild the local railway corpus and its FAISS index.

Run from the repository root with the source CSV in place. This script
executes on import and overwrites derived files, so run it separately
from the query CLI. The first run may download MiniLM weights.
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.preprocessing import MinMaxScaler

# Preserve the source order. Every derived array uses this same row sequence.
df = pd.read_csv("ferrocarriles.csv")

# Serialize before numeric conversion to preserve the original text representation
# used by the bundled encoder. Column order and formatting affect embeddings.
texts = []
for _, row in df.iterrows():
    desc = "; ".join([f"{col}: {row[col]}" for col in df.columns])
    texts.append(desc)

# PK_inicio and PK_fin are positions along the railway. Convert decimal commas
# before parsing the two positions and two length fields as floating point.
spatial_cols = ['PK_inicio', 'PK_fin', 'Longitud', 'Shape__Length']
for col in spatial_cols:
    df[col] = df[col].astype(str).str.replace(',', '.').astype(float)
spatial_features = df[spatial_cols].values

# Scale each field independently across the full dataset. The resulting values
# depend on the current minima and maxima, so rebuild all rows together.
scaler = MinMaxScaler()
spatial_features_norm = scaler.fit_transform(spatial_features).astype('float32')

# Use the same MiniLM checkpoint as the default question encoder. Each row
# produces 384 text features. FAISS expects a dense float32 matrix.
model = SentenceTransformer('all-MiniLM-L6-v2')
text_embeddings = model.encode(texts, convert_to_numpy=True).astype('float32')

# Keep the original 388-column file format. RailwaySearch.semantic reads only
# the first 384 columns because free-text questions lack numeric measurements.
# Changing the order here requires updating that reader as well.
combined_embeddings = np.hstack((text_embeddings, spatial_features_norm))

# IndexFlatL2 stores the vectors in insertion order and needs no training.
# The implicit FAISS identifier is the vector position, starting at zero.
dimension = combined_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(combined_embeddings)

# These writes replace files in the current directory. Keep the CSV, index and
# row mapping together. The text and numeric arrays are inspection artifacts.
faiss.write_index(index, "ferrocarriles_faiss.index")
np.save("texts.npy", np.array(texts))
np.save("spatial_features.npy", spatial_features_norm)
df.to_csv("ferrocarriles_full.csv", index=False)  # Save full DataFrame for later querying

# The current build inserts one vector per CSV row in source order. If a
# future build reorders vectors, save their original CSV positions here.
np.save("row_indices.npy", np.arange(len(df)))

print(f"FAISS index created with {len(df)} records. Dimension: {dimension}. All attributes indexed and full DataFrame saved.")
