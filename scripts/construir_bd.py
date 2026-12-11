# armamos la base de ejemplo con MovieLens: python scripts/construir_bd.py
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from recomendador import db

RAW = RAIZ / "data" / "raw"
N_ITEMS = 100


# separamos "Toy Story (1995)" en nombre y año
def separar_anio(titulo):
    encontrado = re.search(r"\((\d{4})\)\s*$", titulo.strip())
    if not encontrado:
        return titulo.strip(), None
    return titulo[:encontrado.start()].strip(), int(encontrado.group(1))


# todo en minúscula y sin espacios de más
def normalizar_tag(texto):
    return re.sub(r"\s+", " ", str(texto).strip().lower())


def unir_tags(tags):
    return "|".join(sorted(set(tags)))


# la fecha viene en segundos
def fecha(segundos):
    return datetime.fromtimestamp(int(segundos), tz=timezone.utc).isoformat(timespec="seconds")


def main(ruta_db=None):
    ruta_db = Path(ruta_db or db.ruta_db())
    peliculas = pd.read_csv(RAW / "movies.csv")
    notas = pd.read_csv(RAW / "ratings.csv")
    tags = pd.read_csv(RAW / "tags.csv")
    links = pd.read_csv(RAW / "links.csv")

    # usamos como catálogo las 100 más calificadas
    mas_vistas = notas["movieId"].value_counts().head(N_ITEMS).index
    catalogo = peliculas[peliculas["movieId"].isin(mas_vistas)].merge(links, on="movieId", how="left")
    catalogo = catalogo.sort_values("movieId").reset_index(drop=True)
    catalogo["id"] = range(1, len(catalogo) + 1)

    tags = tags[tags["movieId"].isin(mas_vistas)].copy()
    tags["tag"] = tags["tag"].map(normalizar_tag)
    tags_por_pelicula = tags.groupby("movieId")["tag"].apply(unir_tags)
    catalogo["tags"] = catalogo["movieId"].map(tags_por_pelicula).fillna("")

    # a los usuarios les ponemos números nuevos desde el 1
    compras = notas[notas["movieId"].isin(mas_vistas)].copy()
    numero_usuario = {}
    for numero, original in enumerate(sorted(compras["userId"].unique()), start=1):
        numero_usuario[original] = numero
    numero_pelicula = dict(zip(catalogo["movieId"], catalogo["id"]))
    compras["user_id"] = compras["userId"].map(numero_usuario)
    compras["item_id"] = compras["movieId"].map(numero_pelicula)
    compras["created_at"] = compras["timestamp"].map(fecha)

    if ruta_db.exists():
        ruta_db.unlink()
    ruta_db.parent.mkdir(parents=True, exist_ok=True)
    con = db.conectar(ruta_db)
    db.crear_esquema(con)

    for fila in catalogo.itertuples():
        nombre, anio = separar_anio(fila.title)
        imdb = None if pd.isna(fila.imdbId) else f"tt{int(fila.imdbId):07d}"
        tmdb = None if pd.isna(fila.tmdbId) else int(fila.tmdbId)
        con.execute(
            "INSERT INTO items (id, name, anio, generos, tags, movielens_id, imdb_id, tmdb_id) VALUES (?,?,?,?,?,?,?,?)",
            (int(fila.id), nombre, anio, fila.genres, fila.tags, int(fila.movieId), imdb, tmdb),
        )

    primera_compra = compras.groupby("user_id")["created_at"].min()
    for usuario in numero_usuario.values():
        con.execute("INSERT INTO users (id, username, attributes, created_at) VALUES (?,?,?,?)",
                    (usuario, f"cliente_{usuario:04d}", '{"origen": "historico"}', primera_compra[usuario]))

    con.executemany(
        "INSERT INTO preferences (user_id, item_id, rating, fuente, created_at) VALUES (?,?,?,'historico',?)",
        compras[["user_id", "item_id", "rating", "created_at"]].itertuples(index=False, name=None),
    )
    con.commit()

    n_usuarios = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    n_compras = con.execute("SELECT COUNT(*) FROM preferences").fetchone()[0]
    con.close()
    print(f"Base creada en {ruta_db}: {len(catalogo)} películas, {n_usuarios} usuarios, {n_compras} preferencias.")
    return ruta_db


if __name__ == "__main__":
    main()
