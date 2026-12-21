## Laboratory 3: Schema & Tooling

### 3.1 Schema
Our schema consists of two columns:
- `id` (INT64, primary key) and
- `vector` (FLOAT_VECTOR, dim = the dataset's dimension).

The `id` column is a unique identifier for each vector, while the `vector` column stores the actual vector data. This schema is designed to support efficient storage and retrieval of high-dimensional vectors.

**Why this schema, and why it has to look exactly like this:**
- `id` is required by Milvus: every collection needs exactly one primary-key field that uniquely identifies each entity, so we cannot drop it even though the benchmark itself never queries by it directly.
- We set `auto_id=False` and assign `id` ourselves (the dataset row's 0-based position) instead of letting Milvus generate it, because `id` must match the ids used by the dataset's own ground truth (the `neighbor_id` column in `ground_truth.csv`, or the `neighbors` array in the HDF5 datasets). Recall@k is computed by comparing the ids Milvus returns against those ground-truth ids directly — if our ids didn't line up with the dataset's row positions, recall could not be measured at all.
- `vector` is the only other column we need: it is the field Milvus indexes (HNSW) and searches against. No metadata or extra columns are required for the baseline KNN/recall/clustering benchmark, so the schema stays minimal on purpose — extra columns would just be more state to keep in sync across groups for no benefit to the measurement.

### 3.2 Data format & Tooling (CSV vs. HDF5)
We use **Milvus v2.5.10**.

1. **CSV is supported** — Milvus's bulk-import API (`Import`/`BulkWriter`) supports CSV as a source format starting from **v2.5.0**, so our v2.5.10 deployment supports it. 
2. **HDF5 is *not* supported directly.** 
   
   Milvus's import pipeline only accepts JSON, Numpy (`.npy`) and Parquet besides CSV — there is no built-in HDF5 reader, for bulk import or otherwise. <br><br>
   
   We confirmed this is still the case in v2.5.10 while working with the earlier (VIBE) HDF5-format datasets, and worked around it two ways:
   - **What we actually used:** read the HDF5 file in Python with the `h5py` library, then insert the parsed float32 vectors into Milvus through the regular `pymilvus` client (`MilvusClient.insert(...)`), which talks to Milvus over **gRPC**. <br> This bypasses the bulk-import pipeline entirely, so the HDF5-vs-CSV restriction on bulk import doesn't apply — gRPC `insert()` just takes Python/numpy data, regardless of what file format it originally came from.
   - **The alternative we didn't use:** go through Milvus's **bulk insert** path instead of row-by-row gRPC inserts. Since bulk insert doesn't read HDF5 either, this would need an extra conversion step first (HDF5 → CSV/Parquet/Numpy/JSON via `h5py`) before staging the converted file for import. <br> Bulk insert is faster for very large one-time loads, but requires that extra conversion step and the object-storage staging it expects, so for this project the simpler `h5py` + gRPC `insert()` path was enough.
