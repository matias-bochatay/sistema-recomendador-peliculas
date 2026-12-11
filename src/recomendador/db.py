# las tablas de la base y las funciones para leer y guardar
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DB_POR_DEFECTO = RAIZ / "data" / "recomendador.db"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS items (
    id            INTEGER PRIMARY KEY,
    name          TEXT    NOT NULL,
    anio          INTEGER,
    generos       TEXT    NOT NULL,           -- separados por '|'
    tags          TEXT    NOT NULL DEFAULT '', -- etiquetas de los usuarios, separadas por '|'
    movielens_id  INTEGER UNIQUE,
    imdb_id       TEXT,
    tmdb_id       INTEGER
);

CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    username    TEXT    NOT NULL UNIQUE,
    attributes  TEXT    NOT NULL DEFAULT '{}',  -- datos extra en JSON, por ejemplo generos_favoritos
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS preferences (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id),
    item_id     INTEGER NOT NULL REFERENCES items(id),
    rating      REAL    CHECK (rating IS NULL OR (rating >= 0.5 AND rating <= 5)),
    fuente      TEXT    NOT NULL DEFAULT 'api',  -- 'historico' (MovieLens) o 'api'
    created_at  TEXT    NOT NULL,
    UNIQUE (user_id, item_id)
);

CREATE INDEX IF NOT EXISTS idx_pref_user ON preferences(user_id);
CREATE INDEX IF NOT EXISTS idx_pref_item ON preferences(item_id);
"""


# usamos la base de ejemplo, salvo que esté puesta RECOMENDADOR_DB
def ruta_db():
    return Path(os.environ.get("RECOMENDADOR_DB", DB_POR_DEFECTO))


def conectar(ruta=None):
    con = sqlite3.connect(ruta or ruta_db(), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def crear_esquema(con):
    con.executescript(ESQUEMA)
    con.commit()


def ahora():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# si no pasamos user_id, el número lo pone la base
def insertar_usuario(con, username, attributes=None, user_id=None):
    texto = json.dumps(attributes or {}, ensure_ascii=False)
    cursor = con.execute("INSERT INTO users (id, username, attributes, created_at) VALUES (?, ?, ?, ?)",
                         (user_id, username, texto, ahora()))
    con.commit()
    return obtener_usuario(con, cursor.lastrowid)


# buscamos por id, si no está queda en None
def obtener_usuario(con, user_id):
    fila = con.execute("SELECT id, username, attributes FROM users WHERE id = ?", (user_id,)).fetchone()
    if fila is None:
        return None
    return {"id": fila["id"], "username": fila["username"], "attributes": json.loads(fila["attributes"])}


# vemos si ya existe ese username
def existe_username(con, username):
    fila = con.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
    return fila is not None


# acomodamos la película como la pide la API
def item_a_dict(fila):
    generos = []
    if fila["generos"]:
        generos = fila["generos"].split("|")
    tags = [t for t in fila["tags"].split("|") if t]
    return {
        "id": fila["id"],
        "name": fila["name"],
        "attributes": {
            "anio": fila["anio"],
            "generos": generos,
            "tags": tags,
            "imdb_id": fila["imdb_id"],
            "tmdb_id": fila["tmdb_id"],
        },
    }


def listar_items(con):
    filas = con.execute("SELECT * FROM items ORDER BY id")
    return [item_a_dict(fila) for fila in filas]


def obtener_item(con, item_id):
    fila = con.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    if fila is None:
        return None
    return item_a_dict(fila)


# guardamos la compra; si ya estaba sólo cambiamos la nota
def registrar_preferencia(con, user_id, item_id, rating=None, fuente="api"):
    con.execute(
        """
        INSERT INTO preferences (user_id, item_id, rating, fuente, created_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(user_id, item_id) DO UPDATE SET rating = COALESCE(excluded.rating, preferences.rating)
        """,
        (user_id, item_id, rating, fuente, ahora()),
    )
    con.commit()
    fila = con.execute(
        "SELECT user_id, item_id, rating, created_at FROM preferences WHERE user_id = ? AND item_id = ?",
        (user_id, item_id),
    ).fetchone()
    return dict(fila)


# las compras, de la más vieja a la más nueva
def preferencias_usuario(con, user_id):
    filas = con.execute(
        "SELECT item_id, rating, created_at FROM preferences WHERE user_id = ? ORDER BY created_at, id",
        (user_id,),
    )
    return [dict(fila) for fila in filas]
