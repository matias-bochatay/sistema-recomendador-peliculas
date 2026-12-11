# abrimos la demo sobre una copia de la base: python scripts/lanzar_demo.py (--conservar para no borrar)
import importlib
import json
import os
import shutil
import socket
import sys
import threading
import webbrowser
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

ORIGEN = RAIZ / "data" / "recomendador.db"
CLIENTES = RAIZ / "data" / "demo_clientes.json"
PUERTO_INICIAL = 8000
LIBRERIAS = ("fastapi", "uvicorn", "pandas", "numpy", "sklearn")


def verificar_librerias():
    problemas = []
    for nombre in LIBRERIAS:
        try:
            importlib.import_module(nombre)
        except ImportError as e:
            problemas.append(f"  - {nombre}: {e}")
    if problemas:
        lista = "\n".join(problemas)
        sys.exit(f"No se pudieron cargar estas librerías:\n{lista}\n\n"
                 f"Estoy usando este Python: {sys.executable}\n"
                 "Si es el equivocado, elegí otro en Visual Studio Code (Ctrl+Shift+P > Python: Select Interpreter).\n"
                 f'Para instalarlas en este Python:  "{sys.executable}" -m pip install -r requirements.txt')


# buscamos un puerto libre desde el 8000
def puerto_libre(desde=PUERTO_INICIAL, cantidad=11):
    for puerto in range(desde, desde + cantidad):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as prueba:
            try:
                prueba.bind(("127.0.0.1", puerto))
                return puerto
            except OSError:
                continue
    sys.exit(f"No encontré ningún puerto libre entre el {desde} y el {desde + cantidad - 1}.")


# cada puerto usa su propia copia
def ruta_copia(puerto):
    if puerto == PUERTO_INICIAL:
        return RAIZ / "data" / "demo.db"
    return RAIZ / "data" / f"demo_{puerto}.db"


# cargamos los clientes de prueba, sin repetirlos
def sembrar(ruta_db, ruta_clientes=CLIENTES):
    from recomendador import db

    clientes = json.loads(Path(ruta_clientes).read_text(encoding="utf-8"))
    con = db.conectar(ruta_db)
    try:
        ids = {}
        for fila in con.execute("SELECT id, name FROM items"):
            ids[fila["name"]] = fila["id"]
        agregados = 0
        for cliente in clientes:
            if db.existe_username(con, cliente["username"]):
                continue
            atributos = {}
            if cliente.get("generos_favoritos"):
                atributos["generos_favoritos"] = cliente["generos_favoritos"]
            usuario = db.insertar_usuario(con, cliente["username"], atributos)
            for compra in cliente.get("compras", []):
                db.registrar_preferencia(con, usuario["id"], ids[compra["pelicula"]], compra.get("nota"), fuente="api")
            agregados += 1
        return agregados
    finally:
        con.close()


def main():
    sys.stdout.reconfigure(line_buffering=True)
    verificar_librerias()
    conservar = "--conservar" in sys.argv
    abrir_navegador = "--sin-navegador" not in sys.argv

    puerto = puerto_libre()
    if puerto != PUERTO_INICIAL:
        print(f"El puerto {PUERTO_INICIAL} está ocupado (seguramente quedó abierta una demo anterior). Uso el {puerto}.")
    copia = ruta_copia(puerto)

    if conservar and copia.exists():
        print(f"Se conserva la base de la demo anterior ({copia.name}).")
    else:
        try:
            shutil.copyfile(ORIGEN, copia)
        except PermissionError:
            sys.exit(f"No pude copiar la base a {copia.name}: otro programa la está usando.")
    agregados = sembrar(copia)
    if agregados:
        print(f"Se cargaron {agregados} clientes de demostración.")
    os.environ["RECOMENDADOR_DB"] = str(copia)

    import uvicorn

    url = f"http://127.0.0.1:{puerto}/demo"
    if abrir_navegador:
        # esperamos un poco para que el servidor ya esté andando
        threading.Timer(1.5, webbrowser.open, args=[url]).start()
    print(f"Demo en {url}  (Ctrl+C para cortar)")
    uvicorn.run("recomendador.app:app", host="127.0.0.1", port=puerto, log_level="warning")


if __name__ == "__main__":
    main()
