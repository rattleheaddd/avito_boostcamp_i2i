import polars as pl
from i2i.config import DATA_DIR

catalog = pl.scan_parquet(DATA_DIR / "catalog.parquet")
history = pl.scan_parquet(DATA_DIR / "history.parquet")
requests = pl.scan_parquet(DATA_DIR / "requests.parquet")
requests_extra = pl.scan_parquet(DATA_DIR / "requests_extra.parquet")
