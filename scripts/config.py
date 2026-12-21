"""Shared configuration: dataset registry, paths, server connection, agreed parameters."""

import math
import os
from dataclasses import dataclass

DATA_DIR = os.environ.get("DATA_DIR", "/data")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "/results")
MILVUS_URI = os.environ.get("MILVUS_URI", "http://localhost:19530")  # wrapper server and Milvus share the db netns
DB_DIR = os.environ.get("DB_DIR", "/db")  # Milvus data dir, read-only here, for sizes
DB_URL = os.environ.get("DB_URL", "http://db:8000")  # wrapper server (client -> db container)
SERVER_PORT = int(os.environ.get("SERVER_PORT", "8000"))

TABLE = "vectors"  # the one collection; the loaded dataset's name is kept in its description

HF_BASE = "https://huggingface.co/datasets/zuzaj/ADB/resolve/main"


@dataclass(frozen=True)
class Dataset:
    folder: str  # dataset folder name on the HF repo; also the local subdir under DATA_DIR
    rows: int  # train rows
    queries: int  # test rows (queries)
    dim: int
    metric: str  # Milvus metric used (COSINE for all agreed datasets)
    gt_k: int  # neighbors per query available in ground_truth.csv
    radius: float  # query 5/6/7/8 radius: median cosine distance of the 10th true neighbor
    train_bytes: int  # expected train.csv size (from the dataset's own manifest.json)
    test_bytes: int
    gt_bytes: int

    @property
    def name(self) -> str:
        return self.folder

    @property
    def table(self) -> str:
        """Collection name: one fixed name for every dataset (agreed CLI: never named after the dataset)."""
        return TABLE

    @property
    def slug(self) -> str:
        """Folder name with '-' -> '_', for result file names."""
        return self.folder.replace("-", "_")

    @property
    def max_k(self) -> int:
        return min(100, self.gt_k)

    @property
    def dir(self) -> str:
        return os.path.join(DATA_DIR, self.folder)

    def url(self, filename: str) -> str:
        return f"{HF_BASE}/{self.folder}/{filename}"

    def path(self, filename: str) -> str:
        return os.path.join(self.dir, filename)

    @property
    def train_path(self) -> str:
        return self.path("train.csv")

    @property
    def test_path(self) -> str:
        return self.path("test.csv")

    @property
    def gt_path(self) -> str:
        return self.path("ground_truth.csv")


_DATASETS = [
    Dataset("cohere-small-100k", 100_000, 1_000, 768, "COSINE", 1000, 0.142, 963_246_483, 9_630_961, 25_559_683),
    Dataset("nytimes-256-angular", 290_000, 10_000, 256, "COSINE", 1000, 0.604, 998_481_014, 34_410_257, 272_761_894),
    Dataset("glove-200-angular", 1_183_514, 10_000, 200, "COSINE", 100, 0.563, 2_960_283_265, 24_990_632, 26_739_123),
    Dataset("ccnews-nomic-768-normalized", 495_328, 1_000, 768, "COSINE", 100, 0.198, 5_188_746_097, 10_472_536,
            2_553_714),
]

DATASETS = {d.name: d for d in _DATASETS}


def get_dataset(name: str) -> Dataset:
    name = name.replace("_", "-")
    if name in DATASETS:
        return DATASETS[name]
    matches = [d for n, d in DATASETS.items() if n.startswith(name)]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"unknown dataset {name!r}; known: {', '.join(DATASETS)}")


def resolve_dataset(arg: str) -> Dataset:
    """Dataset from a name (short names cohere, nytimes, ccnews, glove work), or from a path to its folder or one
    of its files (e.g. /data/glove-200-angular/train.csv)."""
    if os.sep in arg or os.path.exists(arg):
        p = os.path.abspath(arg)
        if not os.path.isdir(p):
            p = os.path.dirname(p)
        arg = os.path.basename(p)
    return get_dataset(arg)


INDEX_TYPE = "FLAT"  # exact search only, no approximate index
INDEX_PARAMS = {}


def index_params(rows: int) -> dict:
    return dict(INDEX_PARAMS)


KS = [10, 100]
LOAD_BATCH_ROWS = 50_000  # rows read and accumulated at a time (baseline)
MAX_INSERT_BYTES = 32_000_000  # per insert call (Milvus limit is 64 MiB per request)
RADIUS_MAX_HITS = 16384  # Milvus top-k limit, used when counting a whole sphere
BENCH_QUERIES = 100  # test vectors used as parameters of the timed queries
BENCH_SET = 10  # vectors in the set queries (3, 8)
PASSES = 3  # timed passes of every parameter set, after one ignored warm-up pass (baseline)
SEED = 42
MEM_SAMPLE_S = 0.1


def insert_rows_per_call(dim: int) -> int:
    return max(1, MAX_INSERT_BYTES // (4 * dim + 8))


BUILD_COLS = ["group", "system", "version", "dataset", "ingest_s", "index_s", "index_type", "db_mb",
              "index_mb", "peak_mem_mb", "cpu", "cores", "ram_gb", "date"]
QUERY_COLS = ["group", "system", "version", "dataset", "goal", "parameters", "calls", "query_ms", "db_query_ms"]
GROUP = os.environ.get("GROUP", "15")
SYSTEM = "milvus"
DEFAULT_DATASET = "cohere-small-100k"


def default_dataset() -> str:
    return os.environ.get("DATASET") or os.environ.get("DB_DATASET") or DEFAULT_DATASET
