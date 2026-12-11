# probamos la demo
import json
import shutil
import socket

import lanzar_demo

from recomendador import db


def crear(cliente, nombre, generos=None):
    datos = {"username": nombre}
    if generos:
        datos["attributes"] = {"generos_favoritos": generos}
    return cliente.post("/user", json=datos).json()["id"]


def explicacion(cliente, usuario):
    return cliente.get(f"/user/{usuario}/explain").json()


def test_la_pagina_de_la_demo_se_sirve(cliente):
    respuesta = cliente.get("/demo")
    assert respuesta.status_code == 200
    assert "text/html" in respuesta.headers["content-type"]
    assert "Carrusel de recomendaciones" in respuesta.text
    assert respuesta.headers["cache-control"] == "no-store"


def test_explicacion_de_un_usuario_nuevo_sin_generos(cliente):
    e = explicacion(cliente, crear(cliente, "demo_sin_generos"))
    assert e["compras"] == 0
    assert e["peso_colaborativo"] == 0 and e["peso_contenido"] == 0 and e["peso_popularidad"] == 1
    assert "lo más vendido" in e["texto"]


def test_explicacion_de_un_usuario_nuevo_con_generos(cliente):
    e = explicacion(cliente, crear(cliente, "demo_con_generos", ["Animation"]))
    assert e["peso_colaborativo"] == 0
    assert abs(e["peso_contenido"] - 0.4) < 1e-9 and abs(e["peso_popularidad"] - 0.6) < 1e-9
    assert "Animation" in e["texto"]


def test_los_pesos_suman_uno_y_el_colaborativo_crece_con_las_compras(cliente):
    usuario = crear(cliente, "demo_compras")
    anterior = -1
    for item in (1, 2, 3):
        cliente.post(f"/user/{usuario}/preferences", json={"item_id": item})
        e = explicacion(cliente, usuario)
        suma = e["peso_colaborativo"] + e["peso_popularidad"] + e["peso_contenido"]
        assert abs(suma - 1) < 1e-9
        assert e["peso_colaborativo"] > anterior
        anterior = e["peso_colaborativo"]
    assert e["compras"] == 3


def test_usuario_inexistente_en_la_explicacion(cliente):
    assert cliente.get("/user/999999/explain").status_code == 404
    assert cliente.get("/demo/aleatorio/999999").status_code == 404


def test_usuarios_de_ejemplo_con_distinta_cantidad_de_compras(cliente):
    usuarios = cliente.get("/demo/usuarios").json()
    historicos = [u for u in usuarios if u["username"].startswith("cliente_")]
    assert 3 <= len(historicos) <= 6
    compras = [u["compras"] for u in historicos]
    assert compras == sorted(compras)
    assert len({u["id"] for u in usuarios}) == len(usuarios)


def test_los_clientes_creados_aparecen_en_la_lista(cliente):
    usuario = crear(cliente, "aparece_en_la_lista")
    assert usuario in [u["id"] for u in cliente.get("/demo/usuarios").json()]


def test_clientes_de_demostracion(tmp_path):
    copia = tmp_path / "demo.db"
    shutil.copyfile(lanzar_demo.ORIGEN, copia)
    clientes = json.loads(lanzar_demo.CLIENTES.read_text(encoding="utf-8"))
    assert lanzar_demo.sembrar(copia) == len(clientes)
    assert lanzar_demo.sembrar(copia) == 0
    con = db.conectar(copia)
    for cliente in clientes:
        fila = con.execute("SELECT id FROM users WHERE username = ?", (cliente["username"],)).fetchone()
        n = con.execute("SELECT COUNT(*) FROM preferences WHERE user_id = ?", (fila["id"],)).fetchone()[0]
        assert n == len(cliente["compras"])
    con.close()


def test_carrusel_aleatorio_no_repite_ni_incluye_lo_comprado(cliente):
    respuesta = cliente.get("/demo/aleatorio/1?n=10")
    assert respuesta.status_code == 200
    ids = {item["id"] for item in respuesta.json()["items"]}
    comprados = {compra["item_id"] for compra in cliente.get("/user/1/preferences").json()}
    assert len(ids) == 10 and not ids & comprados


def test_lista_de_todos_los_clientes(cliente):
    todos = cliente.get("/demo/clientes").json()
    ids = [u["id"] for u in todos]
    assert len(todos) >= 592 and ids == sorted(ids) and len(set(ids)) == len(ids)
    primero = todos[0]
    assert primero["id"] == 1 and primero["username"] == "cliente_0001"
    assert primero["compras"] == len(cliente.get("/user/1/preferences").json())


def test_si_el_puerto_esta_ocupado_usa_el_siguiente():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as ocupado:
        ocupado.bind(("127.0.0.1", 0))
        puerto = ocupado.getsockname()[1]
        assert lanzar_demo.puerto_libre(puerto, cantidad=3) != puerto


def test_cada_puerto_usa_su_propia_copia_de_la_base():
    assert lanzar_demo.ruta_copia(8000).name == "demo.db"
    assert lanzar_demo.ruta_copia(8001).name == "demo_8001.db"
