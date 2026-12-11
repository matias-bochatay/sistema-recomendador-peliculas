# la API del recomendador; la corremos con: uvicorn recomendador.app:app --app-dir src
import pathlib
import random
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import datos, db
from .modelos import hibrido_final

REENTRENAR_CADA = 100  # volvemos a entrenar cada 100 compras nuevas
PAGINA_DEMO = pathlib.Path(__file__).parent / "static" / "demo.html"

# acá guardamos la conexión, el modelo y cuántas compras nuevas van
con = None
modelo = None
pendientes = 0


# dejamos los nombres y campos como están en api/openapi.yaml
class User(BaseModel):
    id: Optional[int] = Field(None, examples=[10], description="Opcional: si no se envía, se asigna automáticamente")
    username: str = Field(..., min_length=1, max_length=100, examples=["pepitaLaPistolera"])
    attributes: dict = Field(
        default_factory=dict,
        examples=[{"generos_favoritos": ["Comedy", "Animation"]}],
        description="Atributos libres. 'generos_favoritos' se usa para recomendar a usuarios sin historial.",
    )


class Item(BaseModel):
    id: int
    name: str
    attributes: dict


class ItemArray(BaseModel):
    items: list[Item]


class PreferenceIn(BaseModel):
    item_id: int = Field(..., examples=[42])
    rating: Optional[float] = Field(None, ge=0.5, le=5, examples=[4.5],
                                    description="Calificación opcional (0.5 a 5). Sin calificación = sólo compra.")


class Preference(BaseModel):
    user_id: int
    item_id: int
    rating: Optional[float]
    created_at: str


class Error(BaseModel):
    code: str
    message: str


class Explicacion(BaseModel):
    compras: int
    peso_colaborativo: float
    peso_popularidad: float
    peso_contenido: float
    texto: str


class UsuarioEjemplo(BaseModel):
    id: int
    username: str
    compras: int


# cortamos el pedido con un error como el de la especificación
def error(status, code, message):
    raise HTTPException(status_code=status, detail={"code": code, "message": message})


# entrenamos con lo que hay en la base
def entrenar():
    global modelo, pendientes
    compras, items, _ = datos.cargar(con)
    modelo = hibrido_final().entrenar(compras, items)
    pendientes = 0


# así pide FastAPI lo que va al arrancar y al cerrar
@asynccontextmanager
async def ciclo_de_vida(app):
    global con
    con = db.conectar()
    db.crear_esquema(con)
    if con.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0:
        raise RuntimeError("La base no tiene ítems: ejecutar primero  python scripts/construir_bd.py")
    entrenar()
    yield
    con.close()


app = FastAPI(
    title="Sistema Recomendador de Películas - Ciencia de Datos",
    version="1.1.0",
    description="Implementación del TP integrador (UTN FRCU). Extiende la especificación de la cátedra "
                "con el registro de preferencias y la consulta del catálogo.",
    lifespan=ciclo_de_vida,
)
ERRORES = {"default": {"model": Error}}


@app.exception_handler(HTTPException)
async def manejar_http(request, exc):
    detalle = exc.detail
    if not isinstance(detalle, dict):
        detalle = {"code": str(exc.status_code), "message": str(exc.detail)}
    return JSONResponse(status_code=exc.status_code, content=detalle)


@app.exception_handler(RequestValidationError)
async def manejar_validacion(request, exc):
    mensajes = []
    for problema in exc.errors():
        lugar = ".".join(str(parte) for parte in problema["loc"])
        mensajes.append(f"{lugar}: {problema['msg']}")
    return JSONResponse(status_code=400, content={"code": "invalid_input", "message": "; ".join(mensajes)})


# busca el usuario, si no está damos 404
def buscar_usuario(user_id):
    usuario = db.obtener_usuario(con, user_id)
    if usuario is None:
        error(404, "user_not_found", f"No existe el usuario {user_id}")
    return usuario


# armamos un diccionario con película y nota
def historial_de(user_id):
    historial = {}
    for compra in db.preferencias_usuario(con, user_id):
        historial[compra["item_id"]] = compra["rating"]
    return historial


# usamos async para que los pedidos vayan de a uno y no se pisen en la base


@app.post("/user", response_model=User, responses=ERRORES, tags=["Sistema recomendador"],
          summary="Crear usuario.")
async def crear_usuario(user: User):
    if user.id is not None and db.obtener_usuario(con, user.id):
        error(409, "user_exists", f"Ya existe un usuario con id {user.id}")
    if db.existe_username(con, user.username):
        error(409, "username_exists", f"El username '{user.username}' ya está en uso")
    return db.insertar_usuario(con, user.username, user.attributes, user.id)


@app.get("/user/{userId}", response_model=User, responses=ERRORES, tags=["Sistema recomendador"],
         summary="Obtener usuario.")
async def obtener_usuario(userId: int = Path(..., description="ID del usuario")):
    return buscar_usuario(userId)


@app.get("/user/{userId}/recommend", response_model=ItemArray, tags=["Sistema recomendador"],
         responses={400: {"model": Error, "description": "Invalid ID supplied"},
                    404: {"model": Error, "description": "User not found"}, **ERRORES},
         summary="Recomendar")
async def recomendar(userId: int = Path(..., description="ID del usuario"),
                     n: int = Query(..., ge=1, description="número de items a recomendar")):
    if userId < 1:
        error(400, "invalid_id", "El ID de usuario debe ser un entero positivo")
    usuario = buscar_usuario(userId)
    ids = modelo.recomendar(historial_de(userId), usuario["attributes"], n)
    return {"items": [db.obtener_item(con, i) for i in ids]}


@app.post("/user/{userId}/preferences", response_model=Preference, responses=ERRORES,
          tags=["Extensión: preferencias"], summary="Registrar preferencia",
          description="Registra que el usuario compró/vio la película y, opcionalmente, su calificación. "
                      "Si ya existía, actualiza la calificación.")
async def registrar_preferencia(pref: PreferenceIn, userId: int = Path(..., description="ID del usuario")):
    global pendientes
    buscar_usuario(userId)
    if db.obtener_item(con, pref.item_id) is None:
        error(404, "item_not_found", f"No existe el ítem {pref.item_id}")
    guardada = db.registrar_preferencia(con, userId, pref.item_id, pref.rating)
    pendientes += 1
    if pendientes >= REENTRENAR_CADA:
        entrenar()
    return guardada


@app.get("/user/{userId}/preferences", response_model=list[Preference], responses=ERRORES,
         tags=["Extensión: preferencias"], summary="Listar preferencias del usuario")
async def listar_preferencias(userId: int = Path(..., description="ID del usuario")):
    buscar_usuario(userId)
    return [{"user_id": userId, **compra} for compra in db.preferencias_usuario(con, userId)]


@app.get("/items", response_model=ItemArray, tags=["Extensión: catálogo"], summary="Listar el catálogo")
async def listar_items():
    return {"items": db.listar_items(con)}


@app.get("/item/{itemId}", response_model=Item, responses=ERRORES, tags=["Extensión: catálogo"],
         summary="Obtener película")
async def obtener_item(itemId: int):
    item = db.obtener_item(con, itemId)
    if item is None:
        error(404, "item_not_found", f"No existe el ítem {itemId}")
    return item


# desde acá, la pantalla de la demo

# la frase que mostramos en la demo para explicar las recomendaciones
def texto_explicacion(compras, pesos, generos):
    if compras == 0 and pesos["contenido"] == 0:
        return "Sin compras ni géneros: lo más vendido."
    if compras == 0:
        return (f"Sin compras: {pesos['popularidad']:.0%} lo más vendido y "
                f"{pesos['contenido']:.0%} géneros elegidos ({', '.join(generos)}).")
    palabra = "compra" if compras == 1 else "compras"
    return (f"Con {compras} {palabra}: {pesos['colaborativo']:.0%} otros clientes parecidos, "
            f"{pesos['popularidad']:.0%} lo más vendido y {pesos['contenido']:.0%} películas parecidas a las que compró.")


# usuarios con cuántas compras tienen; el filtro es el final de la consulta
def usuarios_con_compras(filtro):
    filas = con.execute("SELECT u.id, u.username, COUNT(p.id) AS compras FROM users u "
                        "LEFT JOIN preferences p ON p.user_id = u.id " + filtro).fetchall()
    return [dict(fila) for fila in filas]


@app.get("/demo", include_in_schema=False)
async def pagina_demo():
    # sin caché, porque el navegador nos mostraba la página vieja
    return FileResponse(PAGINA_DEMO, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/user/{userId}/explain", response_model=Explicacion, responses=ERRORES, tags=["Extensión: demo"],
         summary="Explicar la recomendación",
         description="Devuelve cuánto pesa cada parte del híbrido (colaborativo, popularidad y contenido) para este usuario.")
async def explicar(userId: int = Path(..., description="ID del usuario")):
    usuario = buscar_usuario(userId)
    historial = historial_de(userId)
    pesos = modelo.pesos(historial, usuario["attributes"])
    generos = usuario["attributes"].get("generos_favoritos") or []
    return {"compras": len(historial), "peso_colaborativo": pesos["colaborativo"],
            "peso_popularidad": pesos["popularidad"], "peso_contenido": pesos["contenido"],
            "texto": texto_explicacion(len(historial), pesos, generos)}


@app.get("/demo/usuarios", response_model=list[UsuarioEjemplo], tags=["Extensión: demo"],
         summary="Usuarios de ejemplo (del historial y de la demo)")
async def usuarios_de_ejemplo():
    # del historial elegimos uno parecido a cada cantidad de la lista
    historicos = usuarios_con_compras("WHERE u.username LIKE 'cliente_%' GROUP BY u.id ORDER BY u.id")
    elegidos = []
    for objetivo in (1, 3, 8, 10, 25, 60):
        mejor = None
        for usuario in historicos:
            if usuario in elegidos:
                continue
            if mejor is None or abs(usuario["compras"] - objetivo) < abs(mejor["compras"] - objetivo):
                mejor = usuario
        if mejor is not None:
            elegidos.append(mejor)
    elegidos.sort(key=lambda usuario: usuario["compras"])
    # y sumamos los últimos 8 que no son del historial
    nuevos = usuarios_con_compras("WHERE u.username NOT LIKE 'cliente_%' GROUP BY u.id ORDER BY u.id DESC LIMIT 8")
    nuevos.reverse()
    return elegidos + nuevos


@app.get("/demo/clientes", response_model=list[UsuarioEjemplo], tags=["Extensión: demo"],
         summary="Todos los clientes con su cantidad de compras")
async def todos_los_clientes():
    return usuarios_con_compras("GROUP BY u.id ORDER BY u.id")


@app.get("/demo/aleatorio/{userId}", response_model=ItemArray, responses=ERRORES, tags=["Extensión: demo"],
         summary="Carrusel al azar (el que tiene hoy la web)")
async def carrusel_aleatorio(userId: int = Path(..., description="ID del usuario"), n: int = Query(10, ge=1)):
    buscar_usuario(userId)
    vistos = historial_de(userId)
    disponibles = [item for item in db.listar_items(con) if item["id"] not in vistos]
    return {"items": random.sample(disponibles, min(n, len(disponibles)))}
