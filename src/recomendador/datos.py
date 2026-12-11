# acá leemos la base para entrenar y probar los modelos
import pandas as pd

from . import db


# traemos compras, películas y usuarios en tablas de pandas
def cargar(con=None):
    cerrar = con is None
    if cerrar:
        con = db.conectar()
    try:
        items = pd.read_sql("SELECT id, name, anio, generos, tags FROM items ORDER BY id", con)
        compras = pd.read_sql("SELECT user_id, item_id, rating, fuente, created_at FROM preferences", con)
        usuarios = pd.read_sql("SELECT id, username, attributes, created_at FROM users", con)
    finally:
        if cerrar:
            con.close()
    compras["timestamp"] = pd.to_datetime(compras.pop("created_at"), utc=True, format="ISO8601")
    return compras, items, usuarios
