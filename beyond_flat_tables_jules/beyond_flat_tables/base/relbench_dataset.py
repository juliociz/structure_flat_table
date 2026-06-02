from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Mapping, Optional

import pandas as pd
import pyarrow.parquet as pq
from relbench.base import Database, Dataset, Table

from beyond_flat_tables.config import RAW_DATA_DIR


class LocalAmazonParquetDataset(Dataset):
    """RelBench-compatible dataset built from local parquet tables.

    Expected layout under ``raw_root``:
    - ``db.zip`` (optional): zip archive containing a ``db/`` directory.
    - ``db/*.parquet``: parquet tables with RelBench metadata in schema footer.
    """

    val_timestamp = pd.Timestamp("2015-10-01")
    test_timestamp = pd.Timestamp("2016-01-01")

    def __init__(
        self,
        raw_root: Optional[str | Path] = None,
        db_dir: Optional[str | Path] = None,
        zip_path: Optional[str | Path] = None,
        cache_dir: Optional[str] = None,
        from_timestamp: Optional[pd.Timestamp] = pd.Timestamp("2012-01-01"),
        load_cols: Optional[Mapping[str, list[str]]] = None,
    ) -> None:
        self.raw_root = Path(raw_root) if raw_root is not None else RAW_DATA_DIR
        self.db_dir = Path(db_dir) if db_dir is not None else self.raw_root / "db"
        self.zip_path = Path(zip_path) if zip_path is not None else self.raw_root / "db.zip"
        self.from_timestamp = from_timestamp
        self.load_cols = dict(load_cols) if load_cols is not None else None
        super().__init__(cache_dir=cache_dir)

    def _ensure_db_exists(self) -> None:
        if self.db_dir.exists() and any(self.db_dir.glob("*.parquet")):
            return

        if not self.zip_path.exists():
            raise FileNotFoundError(
                f"Neither parquet directory '{self.db_dir}' nor zip archive '{self.zip_path}' exists."
            )

        self.raw_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(self.zip_path) as archive:
            archive.extractall(self.raw_root)

        if not self.db_dir.exists() or not any(self.db_dir.glob("*.parquet")):
            raise FileNotFoundError(
                f"Zip extracted but '{self.db_dir}' does not contain parquet files."
            )

    def _read_relbench_table(
        self,
        table_name: str,
        parquet_path: Path,
        requested_cols: Optional[list[str]],
    ) -> Table:
        schema = pq.read_schema(parquet_path)
        raw_meta = schema.metadata or {}
        meta = {
            key.decode(): json.loads(value.decode())
            for key, value in raw_meta.items()
            if key in {b"fkey_col_to_pkey_table", b"pkey_col", b"time_col"}
        }

        available = set(schema.names)
        cols_to_read: list[str]
        if requested_cols is None:
            cols_to_read = sorted(available)
        else:
            selected = set(col for col in requested_cols if col in available)
            structural = set()

            pkey_col = meta.get("pkey_col")
            if pkey_col:
                structural.add(pkey_col)

            time_col = meta.get("time_col")
            if time_col:
                structural.add(time_col)

            for fkey_col in (meta.get("fkey_col_to_pkey_table") or {}).keys():
                structural.add(fkey_col)

            cols_to_read = sorted(selected | (structural & available))

        arrow_table = pq.read_table(parquet_path, columns=cols_to_read)
        df = arrow_table.to_pandas()

        for col in df.columns:
            if isinstance(df[col].dtype, pd.StringDtype):
                df[col] = df[col].astype(object)

        time_col = meta.get("time_col")
        if time_col and time_col in df.columns and not pd.api.types.is_datetime64_any_dtype(
            df[time_col]
        ):
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

        return Table(
            df=df,
            fkey_col_to_pkey_table=meta.get("fkey_col_to_pkey_table", {}),
            pkey_col=meta.get("pkey_col"),
            time_col=meta.get("time_col"),
        )

    def make_db(self) -> Database:
        self._ensure_db_exists()

        table_dict: dict[str, Table] = {}
        for parquet_path in sorted(self.db_dir.glob("*.parquet")):
            table_name = parquet_path.stem
            requested = None if self.load_cols is None else self.load_cols.get(table_name)

            if self.load_cols is not None and requested is None:
                continue

            table_dict[table_name] = self._read_relbench_table(
                table_name=table_name,
                parquet_path=parquet_path,
                requested_cols=requested,
            )

        if not table_dict:
            raise RuntimeError(
                f"No table loaded from '{self.db_dir}'. "
                "Check parquet files and load_cols configuration."
            )

        db = Database(table_dict=table_dict)
        if self.from_timestamp is not None:
            db = db.from_(self.from_timestamp)
        return db
