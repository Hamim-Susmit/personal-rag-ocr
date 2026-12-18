"""Optional pgvector mirror. SQLite remains the authoritative text store."""

from hashlib import sha256
import os
from contextlib import contextmanager


@contextmanager
def connection():
    import psycopg

    try:
        with psycopg.connect(os.environ["DOCMIND_PG"], connect_timeout=5) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute(
                "CREATE TABLE IF NOT EXISTS docmind_vectors (workspace text, passage text, embedding vector, PRIMARY KEY(workspace,passage))"
            )
            yield db
    except psycopg.Error as exc:
        raise RuntimeError(
            "Vector database unavailable. Check pgvector and refresh the index."
        ) from exc


def namespace(settings):
    return sha256(str(settings.sqlite_path.resolve()).encode()).hexdigest()


def replace(settings, ids, vectors):
    key = namespace(settings)
    with connection() as db:
        db.execute("DELETE FROM docmind_vectors WHERE workspace=%s", (key,))
        with db.cursor() as cur:
            cur.executemany(
                "INSERT INTO docmind_vectors VALUES (%s,%s,%s::vector)",
                ((key, i, str(v.tolist())) for i, v in zip(ids, vectors, strict=True)),
            )


def search(settings, vector, ids, k):
    with connection() as db:
        return db.execute(
            """SELECT passage,1-(embedding <=> %s::vector) AS score FROM docmind_vectors
            WHERE workspace=%s AND passage=ANY(%s) ORDER BY score DESC NULLS LAST LIMIT %s""",
            (str(vector.tolist()), namespace(settings), list(ids), k),
        ).fetchall()
