import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from sklearn.preprocessing import MinMaxScaler

# Load CSV
df = pd.read_csv("ferrocarriles.csv")

# Convert each record into descriptive text (all attributes)
texts = []
for _, row in df.iterrows():
    desc = "; ".join([f"{col}: {row[col]}" for col in df.columns])
    texts.append(desc)

# Extract spatial features (geometry-related columns)
spatial_cols = ['PK_inicio', 'PK_fin', 'Longitud', 'Shape__Length']
for col in spatial_cols:
    df[col] = df[col].astype(str).str.replace(',', '.').astype(float)
spatial_features = df[spatial_cols].values

# Normalize spatial features
scaler = MinMaxScaler()
spatial_features_norm = scaler.fit_transform(spatial_features).astype('float32')

# Generate text embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
text_embeddings = model.encode(texts, convert_to_numpy=True).astype('float32')

# Combine text + spatial features
combined_embeddings = np.hstack((text_embeddings, spatial_features_norm))

# Create FAISS index
dimension = combined_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(combined_embeddings)

# Save index and data
faiss.write_index(index, "ferrocarriles_faiss.index")
np.save("texts.npy", np.array(texts))
np.save("spatial_features.npy", spatial_features_norm)
df.to_csv("ferrocarriles_full.csv", index=False)  # Save full DataFrame for later querying

# Optionally, save index mapping (row numbers)
np.save("row_indices.npy", np.arange(len(df)))

print(f"FAISS index created with {len(df)} records. Dimension: {dimension}. All attributes indexed and full DataFrame saved.")
