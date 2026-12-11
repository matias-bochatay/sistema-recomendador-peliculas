# Sistema recomendador de películas

Trabajo práctico integrador de Ciencia de Datos (UTN Facultad Regional Concepción del Uruguay).
Autores: Matías Bochatay, Agustín Santos y Facundo Veronesi.

El cliente vende siempre las mismas 100 películas y su carrusel las muestra al azar. Quiere vender un 10% más en 2026 que en 2025, así que hicimos una API que recomienda películas a cada usuario, también a los nuevos.

## Qué hay en el proyecto

- `docs/`: el informe con las 6 fases de CRISP-DM (`TP_Final_CRISP-DM.pdf`) y el reporte para el cliente.
- `src/recomendador/`: el código (`db.py` base, `datos.py` lectura, `modelos.py` modelos, `evaluacion.py` métricas, `app.py` la API).
- `scripts/`: `construir_bd.py` arma la base, `lanzar_demo.py` abre la demo y `graficos_informe.py` genera los gráficos del informe.
- `api/openapi.yaml`: la API de la cátedra más lo que agregamos.
- `data/`: los datos de MovieLens y la base de ejemplo (`recomendador.db`).
- `resultados/`: lo que dio la búsqueda de hiperparámetros.
- `tests/`: pruebas.

## Resultados

Probamos aleatorio, popularidad, contenido, ItemKNN, ALS e híbrido, con validación cruzada de 5 pliegues y un test final de 119 usuarios.

El híbrido le gana al carrusel al azar entre +66% y +91% en NDCG@10. Que las ventas suban un 10% no lo podemos asegurar, para eso hay que hacer una prueba A/B.

## Cómo ejecutarlo

Usamos Python 3.10 o más nuevo.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (en Linux o Mac: source .venv/bin/activate)
pip install -r requirements.txt

python scripts/construir_bd.py    # opcional: vuelve a armar la base
uvicorn recomendador.app:app --app-dir src --reload
```

En http://127.0.0.1:8000/docs podemos probar todo.

Ejemplos con curl:

```bash
curl -X POST http://127.0.0.1:8000/user -H "Content-Type: application/json" \
     -d '{"username": "pepitaLaPistolera", "attributes": {"generos_favoritos": ["Comedy", "Animation"]}}'
curl "http://127.0.0.1:8000/user/593/recommend?n=5"
curl -X POST http://127.0.0.1:8000/user/593/preferences -H "Content-Type: application/json" \
     -d '{"item_id": 33, "rating": 5}'
```

Las pruebas las corremos con `python -m pytest -q`.

Los gráficos del informe los generamos con `python scripts/graficos_informe.py`, que lee los resultados de la búsqueda guardados en `resultados/` y vuelve a calcular la evaluación final. Los deja en la carpeta `graficos/`.

## Demo

Hicimos una pantalla simple para probarlo sin curl:

```bash
python scripts/lanzar_demo.py
```

Usa una copia de la base, trae cuatro clientes de prueba y abre http://127.0.0.1:8000/demo. La cortamos con Ctrl+C. Con `--conservar` no borra lo que creamos antes.

## Endpoints

| Método | Ruta | Origen |
|---|---|---|
| POST | `/user` | cátedra |
| GET | `/user/{userId}` | cátedra |
| GET | `/user/{userId}/recommend?n=` | cátedra |
| POST | `/user/{userId}/preferences` | agregado: la consigna pide guardar compras y la especificación no lo tenía |
| GET | `/user/{userId}/preferences` | agregado |
| GET | `/items`, `/item/{itemId}` | agregado: ver el catálogo |

La demo suma `GET /demo`, `/user/{userId}/explain`, `/demo/usuarios`, `/demo/clientes` y `/demo/aleatorio/{userId}`.

Los errores salen como `{code, message}`: 400 si un dato no sirve, 404 si no existe el usuario o la película y 409 si el id o el username ya existen.

## Decisiones principales

- Cada compra la guardamos en `preferences`. La nota (de 0,5 a 5) es opcional.
- Usamos un híbrido: filtro colaborativo, popularidad y contenido. El colaborativo pesa `w = n / (n + β)`, donde n son las compras, así no fijamos un número.
- Al que no compró nada le damos 60% popularidad y 40% sus géneros favoritos. Si no eligió ninguno, lo más vendido.
- No volvemos a entrenar por cada usuario nuevo. Recalculamos cada 100 compras.
