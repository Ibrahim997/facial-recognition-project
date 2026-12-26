import sqlite3
from contextlib import contextmanager

import numpy as np

from src.recognition.matching import centroid


class Gallery:
    def __init__(self, path, model_id):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.model_id = path, model_id
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS people(
                id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT, name TEXT, normalized TEXT,
                samples INTEGER, center BLOB, created TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(model, normalized))""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def people(self):
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT id,name,samples,created FROM people WHERE model=? ORDER BY normalized",
                    (self.model_id,),
                )
            ]

    def vectors(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT name,center FROM people WHERE model=? ORDER BY id", (self.model_id,)
            ).fetchall()
        return [r["name"] for r in rows], np.array(
            [np.frombuffer(r["center"], np.float32) for r in rows]
        )

    def add(self, name, embeddings):
        center = centroid(embeddings).astype(np.float32)
        with self.connect() as db:
            cur = db.execute(
                "INSERT INTO people(model,name,normalized,samples,center) VALUES(?,?,?,?,?)",
                (self.model_id, name, name.casefold(), len(embeddings), center.tobytes()),
            )
            return cur.lastrowid

    def delete(self, person_id):
        with self.connect() as db:
            return db.execute(
                "DELETE FROM people WHERE id=? AND model=?", (person_id, self.model_id)
            ).rowcount
