"""
Insert one row into `model_results`.

CLI (PowerShell):
  $env:MYSQL_USER="root"
  python insert_row.py --service-id 1
  python insert_row.py --service-id 1 --label haircut --confidence 0.9 --image "C:/a.jpg"
  python insert_row.py --service-id 1 --minimal   # only service_id + datetime (no extra columns)

From your own Python code, use the same helpers (no need to import this file):

    from datetime import datetime
    from salon_vision_db import DetectionRow, get_connection, save_model_result

    conn = get_connection()
    try:
        new_id = save_model_result(
            conn,
            DetectionRow(
                service_id=1,
                event_datetime=datetime.now(),
                image_path=r"C:\\images\\frame.jpg",  # optional if extended columns exist
                label="haircut",
                confidence=0.91,
                bbox={"x1": 10, "y1": 20, "x2": 100, "y2": 200},
            ),
            extended_columns=True,  # False if you did not run sql/extend_model_results.sql
        )
        print(new_id)
    finally:
        conn.close()
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import mysql.connector

from salon_vision_db import DetectionRow, get_connection, save_model_result


def main() -> None:
    p = argparse.ArgumentParser(description="Insert one model_results row.")
    p.add_argument("--service-id", type=int, required=True, help="Existing services.id")
    p.add_argument("--minimal", action="store_true", help="Insert only service_id + datetime")
    p.add_argument("--image", default=None, help="image_path")
    p.add_argument("--label", default=None)
    p.add_argument("--confidence", type=float, default=None)
    p.add_argument("--bbox-json", default=None, help='JSON object, e.g. {"x1":0,"y1":0,"x2":1,"y2":1}')
    args = p.parse_args()

    if not os.environ.get("MYSQL_USER"):
        print('Set MYSQL_USER (e.g. $env:MYSQL_USER="root").', file=sys.stderr)
        sys.exit(1)

    bbox = None
    if args.bbox_json:
        bbox = json.loads(args.bbox_json)
        if not isinstance(bbox, dict):
            print("--bbox-json must be a JSON object.", file=sys.stderr)
            sys.exit(1)

    row = DetectionRow(
        service_id=args.service_id,
        event_datetime=datetime.now(),
        image_path=args.image,
        label=args.label,
        confidence=args.confidence,
        bbox=bbox,
    )

    conn = get_connection()
    try:
        extended = not args.minimal
        try:
            new_id = save_model_result(conn, row, extended_columns=extended, commit=True)
        except mysql.connector.Error as e:
            conn.rollback()
            if extended and "unknown column" in str(e).lower():
                row_min = DetectionRow(service_id=args.service_id, event_datetime=row.event_datetime)
                new_id = save_model_result(conn, row_min, extended_columns=False, commit=True)
                print("Inserted (minimal columns; run sql/extend_model_results.sql for full row).")
            else:
                raise
        else:
            print("Inserted.")
        print("new id:", new_id)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
