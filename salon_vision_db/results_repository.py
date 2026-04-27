"""
Persist detection rows to MySQL `salon_vision.model_results`.

Configure via environment variables:
  MYSQL_HOST (default 127.0.0.1)
  MYSQL_PORT (default 3306)
  MYSQL_USER (required)
  MYSQL_PASSWORD (optional; empty if unset — typical for local root with no password)
  MYSQL_DATABASE (default salon_vision)

Run sql/extend_model_results.sql once if you need label, confidence, bbox, image_path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Sequence

import mysql.connector
from mysql.connector import MySQLConnection


def get_connection() -> MySQLConnection:
    return mysql.connector.connect(
        host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYSQL_PORT", "3306")),
        user=os.environ["MYSQL_USER"],
        password=os.environ.get("MYSQL_PASSWORD", ""),
        database=os.environ.get("MYSQL_DATABASE", "salon_vision"),
    )


@dataclass(frozen=True)
class DetectionRow:
    """One row to store per detection (maps to model_results columns)."""

    service_id: int
    event_datetime: datetime | None = None
    image_path: str | None = None
    label: str | None = None
    confidence: float | None = None
    bbox: Mapping[str, Any] | None = None


def _row_to_params(row: DetectionRow) -> tuple[Any, ...]:
    bbox_json: str | None = None
    if row.bbox is not None:
        bbox_json = json.dumps(row.bbox, separators=(",", ":"))
    return (
        row.service_id,
        row.event_datetime,
        row.image_path,
        row.label,
        row.confidence,
        bbox_json,
    )


INSERT_EXTENDED = """
INSERT INTO model_results
  (service_id, datetime, image_path, label, confidence, bbox_json)
VALUES (%s, %s, %s, %s, %s, %s)
"""


INSERT_MINIMAL = """
INSERT INTO model_results (service_id, datetime)
VALUES (%s, %s)
"""


def save_model_result(
    conn: MySQLConnection,
    row: DetectionRow,
    *,
    extended_columns: bool = True,
    commit: bool = True,
) -> int:
    """
    Insert one detection. Returns new primary key `id`.

    If extended_columns is False, only service_id and datetime are written
    (matches the original dump without extra columns).

    If extended_columns is True and the table has no extra columns, MySQL
    will error — run sql/extend_model_results.sql or set extended_columns=False.

    Set commit=False to leave the transaction open (caller must commit or rollback).
    """
    cur = conn.cursor()
    try:
        if extended_columns:
            cur.execute(INSERT_EXTENDED, _row_to_params(row))
        else:
            cur.execute(
                INSERT_MINIMAL,
                (row.service_id, row.event_datetime),
            )
        if commit:
            conn.commit()
        last_id = cur.lastrowid
        if last_id is None:
            raise RuntimeError("INSERT did not return lastrowid")
        return int(last_id)
    finally:
        cur.close()


def save_model_results_batch(
    conn: MySQLConnection,
    rows: Sequence[DetectionRow],
    *,
    extended_columns: bool = True,
    commit: bool = True,
) -> list[int]:
    """Insert many detections in one transaction. Returns new ids in order.

    Set commit=False to leave the transaction open (caller must commit or rollback).
    """
    cur = conn.cursor()
    ids: list[int] = []
    try:
        for row in rows:
            if extended_columns:
                cur.execute(INSERT_EXTENDED, _row_to_params(row))
            else:
                cur.execute(INSERT_MINIMAL, (row.service_id, row.event_datetime))
            lid = cur.lastrowid
            if lid is None:
                raise RuntimeError("INSERT did not return lastrowid")
            ids.append(int(lid))
        if commit:
            conn.commit()
        return ids
    finally:
        cur.close()
