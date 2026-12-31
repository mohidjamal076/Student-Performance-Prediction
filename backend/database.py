"""Prediction history stored in SQLite."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


class History:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_data TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                probabilities TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL)""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def add_many(self, inputs, results, model_name, model_version):
        """Save all rows in one transaction and return their IDs."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ids = []
        with closing(self._connect()) as con, con:
            for data, result in zip(inputs, results):
                cursor = con.execute(
                    "INSERT INTO predictions (created_at, input_data, "
                    "predicted_category, probabilities, model_name, "
                    "model_version) VALUES (?, ?, ?, ?, ?, ?)",
                    (now, json.dumps(data), result["predicted_category"],
                     json.dumps(result["probabilities"]), model_name,
                     model_version))
                ids.append(cursor.lastrowid)
        return ids

    def list(self, limit=100, offset=0):
        with closing(self._connect()) as con:
            rows = con.execute(
                "SELECT id, created_at, input_data, predicted_category, "
                "probabilities, model_name, model_version FROM predictions "
                "ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return [{"prediction_id": r[0], "created_at": r[1],
                 "input": json.loads(r[2]), "predicted_category": r[3],
                 "probabilities": json.loads(r[4]), "model_name": r[5],
                 "model_version": r[6]} for r in rows]

    def stats(self):
        with closing(self._connect()) as con:
            counts = dict(con.execute(
                "SELECT predicted_category, COUNT(*) FROM predictions "
                "GROUP BY predicted_category").fetchall())
        by_category = {c: counts.get(c, 0) for c in ("Poor", "Average", "Good")}
        return {"total": sum(by_category.values()), "by_category": by_category}
