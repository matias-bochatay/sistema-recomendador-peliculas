# así probamos los modelos: validación cruzada por usuarios y métricas
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split


# apartamos usuarios para el test final, parejos en cantidad de compras
def separar_test_final(interacciones, proporcion=0.2, semilla=42):
    compras = interacciones.groupby("user_id").size()
    cuartil = pd.qcut(compras, 4, labels=False)
    return train_test_split(compras.index.to_numpy(), test_size=proporcion, stratify=cuartil, random_state=semilla)


# precision, recall, NDCG y hit rate de una lista
def metricas_usuario(recomendados, relevantes, k):
    dcg = 0
    aciertos = 0.0
    for posicion, item in enumerate(recomendados[:k]):
        if item in relevantes:
            aciertos += 1.0
            dcg += 1.0 / np.log2(posicion + 2)
    ideal = 0
    for posicion in range(min(len(relevantes), k)):
        ideal += 1.0 / np.log2(posicion + 2)

    recall = 0.0
    if relevantes:
        recall = aciertos / len(relevantes)
    ndcg = 0.0
    if ideal:
        ndcg = dcg / ideal
    return {"precision": aciertos / k, "recall": recall, "ndcg": ndcg, "hit_rate": 1.0 if aciertos > 0 else 0.0}


# le mostramos las primeras g compras y vemos si acierta el resto
def metricas_por_usuario(modelo, prueba, g, k, atributos=None):
    atributos = atributos or {}
    filas = {}
    recomendados_total = set()
    ordenadas = prueba.sort_values(["user_id", "timestamp"])
    for usuario, compras in ordenadas.groupby("user_id", sort=False):
        if len(compras) <= g:
            continue
        conocidas = compras.iloc[:g]
        relevantes = set(compras["item_id"].iloc[g:])
        historial = {}
        for item, rating in zip(conocidas["item_id"], conocidas["rating"]):
            historial[int(item)] = None if pd.isna(rating) else float(rating)
        recomendados = modelo.recomendar(historial, atributos.get(usuario, {}), k)
        recomendados_total.update(recomendados)
        filas[usuario] = metricas_usuario(recomendados, relevantes, k)
    cobertura = len(recomendados_total) / modelo.n_items
    return pd.DataFrame.from_dict(filas, orient="index"), cobertura


# el promedio de todos los usuarios de prueba
def evaluar_en_usuarios(modelo, prueba, g, k, atributos=None):
    por_usuario, cobertura = metricas_por_usuario(modelo, prueba, g, k, atributos)
    promedio = por_usuario.mean().to_dict()
    promedio["cobertura"] = cobertura
    promedio["usuarios"] = len(por_usuario)
    return promedio


# MovieLens no trae géneros favoritos, así que los inventamos con lo que calificaron bien
def generos_favoritos_simulados(interacciones, items, cantidad=2, ruido=False, semilla=0):
    azar = np.random.default_rng(semilla)
    generos_item = {}
    todos = set()
    for item, texto in zip(items["id"], items["generos"]):
        lista = [g for g in texto.split("|") if g not in ("IMAX", "(no genres listed)", "")]
        generos_item[int(item)] = lista
        todos.update(lista)
    todos = sorted(todos)

    favoritos = {}
    for usuario, compras in interacciones.groupby("user_id"):
        buenas = compras[compras["rating"] >= 4]
        if len(buenas) == 0:
            buenas = compras
        conteo = {}
        for item in buenas["item_id"]:
            for genero in generos_item[int(item)]:
                conteo[genero] = conteo.get(genero, 0) + 1
        # los más repetidos; si empatan, por orden alfabético
        elegidos = sorted(conteo, key=lambda g: (-conteo[g], g))[:cantidad]
        if ruido and elegidos:
            otros = [g for g in todos if g not in elegidos]
            elegidos[-1] = str(azar.choice(otros))
        favoritos[usuario] = {"generos_favoritos": elegidos}
    return favoritos


# una fila por pliegue y por g
def validacion_cruzada(fabrica, interacciones, items, gs=(0, 1, 3, 5, 7), k=10, pliegues=5, semilla=42,
                       atributos=None):
    usuarios = np.array(sorted(interacciones["user_id"].unique()))
    partes = KFold(n_splits=pliegues, shuffle=True, random_state=semilla)
    filas = []
    for pliegue, (entrenamiento, prueba) in enumerate(partes.split(usuarios)):
        datos_entrenamiento = interacciones[interacciones["user_id"].isin(usuarios[entrenamiento])]
        datos_prueba = interacciones[interacciones["user_id"].isin(usuarios[prueba])]
        modelo = fabrica().entrenar(datos_entrenamiento, items)
        for g in gs:
            fila = evaluar_en_usuarios(modelo, datos_prueba, g, k, atributos)
            fila.update({"pliegue": pliegue, "g": g, "modelo": modelo.nombre})
            filas.append(fila)
    return pd.DataFrame(filas)


def resumen(cv, metricas=("precision", "recall", "ndcg", "hit_rate", "cobertura")):
    return cv.groupby(["modelo", "g"])[list(metricas)].agg(["mean", "std"])


# probamos cada combinación de valores
def busqueda_grilla(crear, grilla, interacciones, items, gs=(1, 3, 5, 7), metrica="ndcg", **otros):
    filas = []
    for valores in grilla:
        def fabrica():
            return crear(**valores)

        inicio = time.perf_counter()
        cv = validacion_cruzada(fabrica, interacciones, items, gs=gs, **otros)
        segundos = time.perf_counter() - inicio
        por_g = cv.groupby("g")[metrica].mean()
        por_pliegue = cv.groupby("pliegue")[metrica].mean()

        fila = dict(valores)
        for g, valor in por_g.items():
            fila[f"{metrica}_g{g}"] = valor
        fila["puntaje"] = por_g.mean()
        fila["desvio"] = por_pliegue.std()
        fila["cobertura"] = cv["cobertura"].mean()
        fila["segundos"] = segundos
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    return tabla.sort_values("puntaje", ascending=False).reset_index(drop=True)
