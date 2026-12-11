# probamos la API


def crear(cliente, nombre):
    return cliente.post("/user", json={"username": nombre}).json()["id"]


def recomendados(cliente, usuario, n):
    respuesta = cliente.get(f"/user/{usuario}/recommend?n={n}")
    return [item["id"] for item in respuesta.json()["items"]]


def test_crear_y_obtener_usuario(cliente):
    datos = {"username": "pepitaLaPistolera", "attributes": {"generos_favoritos": ["Comedy"]}}
    respuesta = cliente.post("/user", json=datos)
    assert respuesta.status_code == 200
    usuario = respuesta.json()
    assert usuario["username"] == "pepitaLaPistolera" and usuario["id"] > 0
    assert cliente.get(f"/user/{usuario['id']}").json() == usuario


def test_username_duplicado(cliente):
    crear(cliente, "repetido")
    respuesta = cliente.post("/user", json={"username": "repetido"})
    assert respuesta.status_code == 409 and set(respuesta.json()) == {"code", "message"}


def test_usuario_inexistente(cliente):
    assert cliente.get("/user/999999").status_code == 404
    assert cliente.get("/user/999999/recommend?n=5").status_code == 404


def test_parametros_invalidos(cliente):
    assert cliente.get("/user/abc/recommend?n=5").status_code == 400
    assert cliente.get("/user/1/recommend").status_code == 400
    assert cliente.get("/user/1/recommend?n=0").status_code == 400


def test_recomendacion_usuario_historico(cliente):
    respuesta = cliente.get("/user/1/recommend?n=10")
    assert respuesta.status_code == 200
    ids = {item["id"] for item in respuesta.json()["items"]}
    comprados = {compra["item_id"] for compra in cliente.get("/user/1/preferences").json()}
    assert len(ids) == 10
    assert not comprados & ids, "no debe recomendar lo que ya compró"


def test_usuario_nuevo_y_preferencias(cliente):
    usuario = crear(cliente, "nuevo_sin_datos")
    antes = recomendados(cliente, usuario, 5)
    assert len(antes) == 5
    ruta = f"/user/{usuario}/preferences"
    respuesta = cliente.post(ruta, json={"item_id": antes[0], "rating": 5})
    assert respuesta.status_code == 200 and respuesta.json()["rating"] == 5
    assert antes[0] not in recomendados(cliente, usuario, 5)
    assert cliente.post(ruta, json={"item_id": 1000}).status_code == 404
    assert cliente.post(ruta, json={"item_id": 1, "rating": 9}).status_code == 400


def test_n_mayor_al_catalogo(cliente):
    usuario = crear(cliente, "pide_todo")
    assert len(recomendados(cliente, usuario, 500)) == 100


def test_catalogo(cliente):
    assert len(cliente.get("/items").json()["items"]) == 100
    assert cliente.get("/item/1").json()["name"] == "Toy Story"
