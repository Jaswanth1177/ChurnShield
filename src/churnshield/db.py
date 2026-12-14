"""PostgreSQL access layer (SQLAlchemy Core + pandas)."""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from typing import Any, Iterable

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from . import config

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    return create_engine(config.DATABASE_URL, pool_pre_ping=True, future=True)


def init_schema(reset: bool = False, engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    with engine.begin() as conn:
        if reset:
            conn.exec_driver_sql((config.SQL_DIR / "drop.sql").read_text())
        conn.exec_driver_sql((config.SQL_DIR / "schema.sql").read_text())
    log.info("Schema ready%s", " (reset)" if reset else "")


def truncate(tables: Iterable[str], engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))


def write_df(df: pd.DataFrame, table: str, engine: Engine | None = None) -> int:
    engine = engine or get_engine()
    df.to_sql(table, engine, if_exists="append", index=False, method="multi", chunksize=1000)
    return len(df)


def read_df(query: str, params: dict[str, Any] | None = None, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params or {})


def execute(query: str, params: dict[str, Any] | None = None, engine: Engine | None = None):
    engine = engine or get_engine()
    with engine.begin() as conn:
        return conn.execute(text(query), params or {})


def _jsonable(obj: Any) -> Any:
    import numpy as np
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def log_run(stage: str, name: str, metrics: dict[str, Any], engine: Engine | None = None) -> None:
    execute(
        "INSERT INTO model_runs (stage, name, metrics) VALUES (:s, :n, CAST(:m AS JSONB))",
        {"s": stage, "n": name, "m": json.dumps(_jsonable(metrics))},
        engine,
    )


def latest_run(name: str, engine: Engine | None = None) -> dict[str, Any] | None:
    df = read_df(
        "SELECT metrics, created_at FROM model_runs WHERE name = :n ORDER BY run_id DESC LIMIT 1",
        {"n": name}, engine,
    )
    if df.empty:
        return None
    return df.iloc[0]["metrics"]


def db_available() -> bool:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # pragma: no cover
        return False


def load_customers(where: str = "", params: dict[str, Any] | None = None, engine: Engine | None = None) -> pd.DataFrame:
    df = read_df(f"SELECT * FROM customers {where}", params, engine)
    for c in ("monthly_charges", "total_charges"):
        df[c] = df[c].astype(float)
    return df
