"""DDL for the benchmark collection (Milvus standalone). The two parts are run at different times.

  | column | type                | notes                                    |
  | id     | INT64, primary key  | auto_id=False, 0-based row position      |
  | vector | FLOAT_VECTOR(dim)   | float32, dim taken from the dataset      |

Collection name: always config.TABLE; its description holds the name of the loaded dataset (read by `db exec`).
"""
from pymilvus import DataType

import config


# SCHEMA PART: run before loading
def create_collection(client, ds: config.Dataset) -> None:
    """Drop (if present) and create the collection with id + vector, no index."""
    if client.has_collection(ds.table):
        client.drop_collection(ds.table)
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False, description=ds.name)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=ds.dim)
    client.create_collection(collection_name=ds.table, schema=schema)


# INDEX PART: run after loading
def create_index(client, ds: config.Dataset) -> None:
    """FLAT (exact, brute force), metric COSINE. Built asynchronously."""
    ip = client.prepare_index_params()
    ip.add_index(field_name="vector", index_type=config.INDEX_TYPE, metric_type=ds.metric,
                 params=config.index_params(ds.rows))
    client.create_index(collection_name=ds.table, index_params=ip, sync=False)
