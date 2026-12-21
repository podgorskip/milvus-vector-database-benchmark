## Laboratory 2: Technology & Set-up

### 2.1 About Milvus (general)

#### 2.1.1 **Deployment modes** 
Milvus runs either as a **standalone server** or embedded as a **Python library**:
  - *Standalone* (what we use) needs **3 components**, which is why `docker-compose.yml` has 3 services even for a single node: the `milvus` process itself, **etcd** (cluster metadata) and an **object store** (MinIO/S3, where segment and index files actually live).
  - *Milvus Lite* is a pure-Python, in-process build (just `pip install pymilvus`, no server, no etcd/MinIO) single-process only and missing some index types (no HNSW; FLAT, IVF_FLAT and AUTOINDEX only). We tried it for the new baseline but it costs a fixed ~17–52 ms per query, so we use standalone in a single container (embedded etcd, local storage).

#### 2.1.2 **Where it excels** 
Large-scale approximate nearest-neighbor search at low latency with tunable recall (via Knowhere's graph/quantization index backends), and **hybrid queries** — combining a vector search with scalar filters in one call.

#### 2.1.3 **Bottlenecks**
A collection's index must be loaded into memory (`load_collection()`) before it can be searched, so in-memory index types are capped by available RAM, not CPU.

#### **2.1.4 In-memory by default, but changeable** 
`FLAT`/`HNSW`/`IVF_*` indexes are held fully in RAM once loaded. For data too big for RAM, Milvus also supports disk-resident indexing (`DISKANN`) and tiered storage, trading latency for a much smaller memory footprint — not something we needed, since all our datasets' raw sizes fit comfortably in the container's RAM.

#### **2.1.5 Index types supported** 
`FLAT` (exact), `IVF_FLAT`/`IVF_SQ8`/`IVF_PQ` (quantized), `HNSW` (graph — what we use), `SCANN`, `DISKANN` (disk-resident) for float vectors; GPU variants (`GPU_IVF_FLAT`, `GPU_IVF_PQ`, `GPU_CAGRA`) if a GPU is attached; plus separate index types for binary (`BIN_FLAT`, `BIN_IVF_FLAT`) and sparse vectors (`SPARSE_INVERTED_INDEX`, `SPARSE_WAND`).


#### **2.1.6 Not just vector search** 
A collection can carry ordinary scalar fields (int, string, bool, JSON, array, …) next to the vector field. `search()` accepts a `filter="..."` boolean expression to combine ANN search with scalar conditions (hybrid search), and `query()` does plain scalar lookups with no vector involved at all — which is exactly what our own `check.py` uses (`client.query(..., filter="id in [...]")`) to fetch rows by id.
