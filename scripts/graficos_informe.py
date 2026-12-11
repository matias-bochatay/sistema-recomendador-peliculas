# genera los gráficos del informe (Imagen 1 a 17), todos con el mismo estilo
# uso: python scripts/graficos_informe.py [carpeta_de_salida]
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
os.environ.setdefault("RECOMENDADOR_DB", str(RAIZ / "data" / "recomendador.db"))

from recomendador import datos, modelos  # noqa: E402
from recomendador import evaluacion as ev  # noqa: E402

SALIDA = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "graficos"
SALIDA.mkdir(parents=True, exist_ok=True)
RESULTADOS = RAIZ / "resultados"

# ---------- estilo común ----------
AZUL, NARANJA, AQUA, AMARILLO = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, VERDE, VIOLETA, ROJO = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
GRIS, TEXTO, TEXTO2, GRILLA = "#8c8c8c", "#191919", "#666666", "#e8e8e8"
ANCHO = 6.5  # pulgadas: el ancho útil de la página, así el tamaño de letra queda igual que en el texto

plt.rcParams.update({
    "font.family": ["Lato", "DejaVu Sans"], "font.size": 9, "text.color": TEXTO,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXTO2, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.8,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.frameon": False, "legend.fontsize": 8.5, "figure.facecolor": "white",
    "savefig.facecolor": "white",
})
ESCALA = LinearSegmentedColormap.from_list("azul", ["#eef5fd", "#9cc4f0", "#257de0", "#0d3b75"])

NOMBRES = {"aleatorio": "Aleatorio", "popularidad": "Popularidad", "contenido": "Contenido",
           "item_knn": "ItemKNN", "als": "ALS", "hibrido": "Híbrido (ItemKNN)", "hibrido_als": "Híbrido (ALS)"}
COLORES = {"aleatorio": GRIS, "popularidad": AMARILLO, "contenido": AQUA, "item_knn": AZUL,
           "als": NARANJA, "hibrido": VIOLETA, "hibrido_als": MAGENTA}
ORDEN = list(NOMBRES)


def numero(v, pos=None):
    # números al estilo del informe: coma decimal y punto de miles
    if abs(v) >= 1000 and float(v).is_integer():
        return f"{int(v):,}".replace(",", ".")
    return f"{v:g}".replace(".", ",")


def guardar(fig, nombre):
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            if type(eje.get_major_formatter()) is matplotlib.ticker.ScalarFormatter:
                eje.set_major_formatter(matplotlib.ticker.FuncFormatter(numero))
    fig.savefig(SALIDA / f"{nombre}.png", dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("listo:", nombre)


def solo_horizontal(ax):
    # grilla sólo en y, para que no moleste
    ax.grid(axis="x", visible=False)


def mapa_calor(ax, df, filas, columnas, vmin, vmax, etiqueta_filas, etiqueta_columnas, titulo=None, decimales=3, tam=7):
    tabla = df.pivot_table(index=filas, columns=columnas, values="puntaje")
    ax.imshow(tabla.values, cmap=ESCALA, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(tabla.shape[1]), [numero(v) for v in tabla.columns])
    ax.set_yticks(range(tabla.shape[0]), [numero(v) for v in tabla.index])
    ax.set_xlabel(etiqueta_columnas)
    ax.set_ylabel(etiqueta_filas)
    ax.grid(False)
    for lado in ax.spines.values():
        lado.set_visible(False)
    ax.tick_params(length=0)
    if titulo:
        ax.set_title(titulo)
    medio = (vmin + vmax) / 2
    mejor = np.unravel_index(np.argmax(tabla.values), tabla.shape)
    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            v = tabla.values[i, j]
            ax.text(j, i, f"{v:.{decimales}f}".replace(".", ","), ha="center", va="center", fontsize=tam,
                    color="white" if v > medio else TEXTO, fontweight="bold" if (i, j) == mejor else "normal")


def barra_color(fig, ax, vmin, vmax):
    sm = plt.cm.ScalarMappable(cmap=ESCALA, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("NDCG@10", color=TEXTO2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)


# ---------- datos ----------
interacciones, items, usuarios = datos.cargar()
ratings_raw = pd.read_csv(RAIZ / "data" / "raw" / "ratings.csv")
compras_usuario = interacciones.groupby("user_id").size()
compras_pelicula = interacciones.groupby("item_id").size()
generos_lista = items["generos"].str.split("|")
tags_lista = items["tags"].apply(lambda s: [t for t in s.split("|") if t])
frec_generos = generos_lista.explode().value_counts()


# ---------- Fase 2 ----------
def imagen_1():
    fig, ax = plt.subplots(figsize=(ANCHO, 3.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(-6, 60)
    ax.axis("off")
    tablas = {
        "users": (1, 49.4, [("id", "PK"), ("username", ""), ("attributes", ""), ("created_at", "")]),
        "preferences": (38, 54, [("id", "PK"), ("user_id", "FK"), ("item_id", "FK"), ("rating", ""), ("fuente", ""), ("created_at", "")]),
        "items": (75, 44.8, [("id", "PK"), ("name", ""), ("anio", ""), ("generos", ""), ("tags", ""), ("movielens_id", ""), ("imdb_id", ""), ("tmdb_id", "")]),
    }
    ancho, alto_fila = 24, 4.6
    cajas = {}
    for nombre, (x, y_top, campos) in tablas.items():
        alto = alto_fila * (len(campos) + 1)
        ax.add_patch(FancyBboxPatch((x, y_top - alto), ancho, alto, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="white", ec="#bdbdbd", lw=1))
        ax.add_patch(FancyBboxPatch((x, y_top - alto_fila), ancho, alto_fila, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=AZUL, ec=AZUL, lw=1))
        ax.text(x + ancho / 2, y_top - alto_fila / 2, nombre, ha="center", va="center", color="white", fontweight="bold", fontsize=10)
        for i, (campo, marca) in enumerate(campos):
            y = y_top - alto_fila * (i + 1.5)
            ax.text(x + 2, y, campo, va="center", fontsize=9)
            if marca:
                ax.text(x + ancho - 2, y, marca, va="center", ha="right", fontsize=8, color=NARANJA, fontweight="bold")
        cajas[nombre] = (x, y_top, alto)
    # relaciones (un usuario tiene muchas preferencias, una película aparece en muchas)
    y_user = 49.4 - alto_fila * 1.5      # fila id de users
    y_pref_user = 54 - alto_fila * 2.5   # fila user_id de preferences
    y_pref_item = 54 - alto_fila * 3.5   # fila item_id de preferences
    y_item = 44.8 - alto_fila * 1.5      # fila id de items
    ax.plot([1 + ancho, 38], [y_user, y_pref_user], color=GRIS, lw=1.5)
    ax.plot([38 + ancho, 75], [y_pref_item, y_item], color=GRIS, lw=1.5)
    ax.text(1 + ancho + 1, y_user + 1.4, "1", fontsize=9, color=TEXTO2, fontweight="bold")
    ax.text(38 - 2.2, y_pref_user + 1.4, "N", fontsize=9, color=TEXTO2, fontweight="bold")
    ax.text(38 + ancho + 0.8, y_pref_item + 1.4, "N", fontsize=9, color=TEXTO2, fontweight="bold")
    ax.text(75 - 2, y_item + 1.4, "1", fontsize=9, color=TEXTO2, fontweight="bold")
    ax.text(50, -3.5, "Cada par (user_id, item_id) figura una sola vez en preferences", ha="center", fontsize=8.5, color=TEXTO2)
    ax.set_title("Relaciones entre las tres tablas de la base")
    guardar(fig, "Imagen 1 - Diagrama de relaciones entre las tablas")


def imagen_2():
    conteo = interacciones["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(ANCHO, 3.2))
    ax.bar([f"{v:g}".replace(".", ",") for v in conteo.index], conteo.values, color=AZUL, width=0.68)
    for i, v in enumerate(conteo.values):
        ax.text(i, v + conteo.max() * 0.012, f"{v:,}".replace(",", "."), ha="center", fontsize=7.5, color=TEXTO2)
    ax.set_title("Distribución de las calificaciones")
    ax.set_xlabel("Calificación (estrellas)")
    ax.set_ylabel("Cantidad de compras")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", ".")))
    solo_horizontal(ax)
    guardar(fig, "Imagen 2 - Distribucion de las calificaciones")


def imagen_3():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(ANCHO, 3.8), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08})
    ax.hist(compras_usuario, bins=range(0, 105, 5), color=AZUL, rwidth=0.88)
    media = compras_usuario.mean()
    ax.axvline(7.5, color=NARANJA, lw=1.8, ls="--")
    ax.axvline(media, color=TEXTO, lw=1.4)
    ax.legend(handles=[Line2D([], [], color=NARANJA, lw=1.8, ls="--", label="Lo que dijo el cliente (7 u 8 compras)"),
                       Line2D([], [], color=TEXTO, lw=1.4, label=f"Media de nuestros datos ({media:.1f} compras)".replace(".", ","))],
              loc="upper right")
    ax.set_title("Cantidad de compras por usuario")
    ax.set_ylabel("Cantidad de usuarios")
    solo_horizontal(ax)
    bx.boxplot(compras_usuario, vert=False, widths=0.55, patch_artist=True, boxprops=dict(facecolor="#9cc4f0", edgecolor=AZUL),
               medianprops=dict(color=TEXTO, lw=1.6), whiskerprops=dict(color=AZUL), capprops=dict(color=AZUL),
               flierprops=dict(marker="o", markersize=3, markerfacecolor=AZUL, markeredgecolor="white", markeredgewidth=0.5))
    bx.set_yticks([])
    bx.set_xlabel("Compras")
    bx.grid(False)
    bx.spines["left"].set_visible(False)
    guardar(fig, "Imagen 3 - Compras por usuario")


def imagen_4():
    vistas = ratings_raw["movieId"].value_counts().values
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 3.3), gridspec_kw={"wspace": 0.32})
    a1.plot(range(1, len(vistas) + 1), vistas, color=GRIS, lw=1.8, label="Todo MovieLens")
    a1.plot(range(1, 101), vistas[:100], color=AZUL, lw=2.8, label="Las 100 del catálogo")
    a1.set_xscale("log")
    a1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(numero))
    a1.set_title("Todo MovieLens")
    a1.set_xlabel("Películas, de más a menos vista (escala log)")
    a1.set_ylabel("Calificaciones por película")
    a1.legend(loc="upper right")
    ordenadas = compras_pelicula.sort_values(ascending=False)
    a2.bar(range(1, 101), ordenadas.values, color=AZUL, width=0.8)
    a2.set_title("Nuestro catálogo")
    a2.set_xlabel("Películas, de más a menos compradas")
    a2.set_ylabel("Compras por película")
    solo_horizontal(a2)
    guardar(fig, "Imagen 4 - Cola larga y compras por pelicula")


def imagen_5():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 3.9), gridspec_kw={"width_ratios": [5, 4], "wspace": 0.34})
    fg = frec_generos.sort_values()
    a1.barh(fg.index, fg.values, color=AZUL, height=0.68)
    for i, v in enumerate(fg.values):
        a1.text(v + 0.8, i, str(v), va="center", fontsize=7.5, color=TEXTO2)
    a1.set_title("Películas por género")
    a1.set_xlabel("Películas")
    a1.grid(axis="y", visible=False)
    a1.tick_params(axis="y", labelsize=8)
    decadas = (items["anio"] // 10 * 10).value_counts().sort_index()
    a2.bar([f"{d}s" for d in decadas.index], decadas.values, color=AZUL, width=0.68)
    a2.tick_params(axis="x", labelsize=7.5)
    for i, v in enumerate(decadas.values):
        a2.text(i, v + 0.6, str(v), ha="center", fontsize=7.5, color=TEXTO2)
    a2.set_title("Películas por década")
    a2.set_ylabel("Películas")
    solo_horizontal(a2)
    guardar(fig, "Imagen 5 - Generos y decadas")


def imagen_6():
    cant = tags_lista.str.len()
    fig, ax = plt.subplots(figsize=(ANCHO, 3.2))
    ax.hist(cant.clip(upper=30), bins=np.arange(-0.5, 31.5), color=AZUL, rwidth=0.88)
    ax.set_title("Cantidad de etiquetas por película")
    ax.set_xlabel("Etiquetas (las películas con 30 o más van juntas en la última barra)")
    ax.set_ylabel("Películas")
    solo_horizontal(ax)
    sin = int((cant == 0).sum())
    ax.text(0.98, 0.9, f"{sin} películas sin ninguna etiqueta", transform=ax.transAxes, ha="right", fontsize=8.5, color=NARANJA, fontweight="bold")
    guardar(fig, "Imagen 6 - Etiquetas por pelicula")


def imagen_7():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 3.2), gridspec_kw={"wspace": 0.3})
    por_anio = interacciones["timestamp"].dt.year.value_counts().sort_index()
    a1.bar(por_anio.index, por_anio.values, color=AZUL, width=0.75)
    a1.set_title("Compras por año")
    a1.set_ylabel("Compras")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", ".")))
    solo_horizontal(a1)
    nota = interacciones.groupby("user_id")["rating"].mean()
    a2.hist(nota, bins=20, color=AZUL, rwidth=0.88)
    a2.set_title("Nota promedio de cada usuario")
    a2.set_xlabel("Nota promedio")
    a2.set_ylabel("Usuarios")
    solo_horizontal(a2)
    guardar(fig, "Imagen 7 - Compras por anio y nota promedio por usuario")


# ---------- Fase 4 (se leen las búsquedas ya guardadas en resultados/) ----------
def imagen_8():
    res = pd.read_csv(RESULTADOS / "busqueda_item_knn.csv")
    fig, ax = plt.subplots(figsize=(ANCHO, 3.5))
    for usar, color, etiqueta in [(True, AZUL, "Pesando por la nota"), (False, NARANJA, "Todas las compras iguales")]:
        d = res[res["usar_rating"] == usar].sort_values("k")
        ax.plot(d["k"], d["puntaje"], marker="o", ms=4.5, color=color, lw=2, label=etiqueta)
    elegido = res[(res["k"] == 75) & (res["usar_rating"])].iloc[0]
    ax.plot([75], [elegido["puntaje"]], marker="o", ms=9, mfc="none", mec=TEXTO, mew=1.4)
    ax.set_ylim(top=elegido["puntaje"] + 0.0045)
    ax.text(75, elegido["puntaje"] + 0.0012, "Elegido: k = 75", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("ItemKNN: NDCG@10 según la cantidad de vecinos")
    ax.set_xlabel("k (vecinas por película)")
    ax.set_ylabel("NDCG@10 (promedio g = 1, 3, 5, 7)")
    ax.legend(loc="lower right")
    guardar(fig, "Imagen 8 - ItemKNN segun la cantidad de vecinos")


def imagen_9():
    res = pd.read_csv(RESULTADOS / "busqueda_contenido.csv")
    fig, ax = plt.subplots(figsize=(ANCHO * 0.82, 3.6))
    vmin, vmax = res["puntaje"].min(), res["puntaje"].max()
    mapa_calor(ax, res, "peso_tags", "peso_decada", vmin, vmax, "Peso de las etiquetas", "Peso de la década",
               "Contenido: NDCG@10 según los pesos")
    barra_color(fig, ax, vmin, vmax)
    guardar(fig, "Imagen 9 - Contenido segun los pesos de etiquetas y decada")


def imagen_10():
    res = pd.read_csv(RESULTADOS / "busqueda_als.csv")
    vmin, vmax = res["puntaje"].min(), res["puntaje"].max()
    fig, ejes = plt.subplots(2, 2, figsize=(ANCHO, 5.6), gridspec_kw={"hspace": 0.5, "wspace": 0.25})
    for ax, f in zip(ejes.flat, [8, 16, 32, 64]):
        mapa_calor(ax, res[res["factores"] == f], "reg", "alpha", vmin, vmax, "reg", "alpha", f"{f} factores", tam=6)
    barra_color(fig, ejes, vmin, vmax)
    guardar(fig, "Imagen 10 - ALS segun reg y alpha para cada cantidad de factores")


def imagen_11():
    res = pd.read_csv(RESULTADOS / "busqueda_als.csv")
    d = res.loc[res.groupby("factores")["puntaje"].idxmax()].sort_values("factores")
    fig, ax = plt.subplots(figsize=(ANCHO, 3.3))
    ax.errorbar(d["factores"], d["puntaje"], yerr=d["desvio"], marker="o", ms=6, color=NARANJA, lw=2, capsize=4, ecolor="#f9b48f", elinewidth=1.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(d["factores"], d["factores"].astype(int).astype(str))
    ax.minorticks_off()
    for x, y in zip(d["factores"], d["puntaje"]):
        ax.text(x, y - 0.007, f"{y:.3f}".replace(".", ","), ha="center", va="top", fontsize=8.5, color=TEXTO,
                bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)
    ax.set_title("ALS: mejor NDCG@10 según la cantidad de factores")
    ax.set_xlabel("Factores latentes")
    ax.set_ylabel("NDCG@10 (promedio g = 1, 3, 5, 7)")
    guardar(fig, "Imagen 11 - ALS segun la cantidad de factores")


def imagen_12():
    res = pd.read_csv(RESULTADOS / "busqueda_hibrido.csv")
    vmin, vmax = res["puntaje"].min(), res["puntaje"].max()
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 3.8), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, cf, nombre in zip(ejes, ["item_knn", "als"], ["Híbrido con ItemKNN", "Híbrido con ALS"]):
        mapa_calor(ax, res[res["colaborativo"] == cf], "beta", "peso_contenido", vmin, vmax, "β", "c (peso del contenido)", nombre, tam=6.5)
    ejes[1].set_ylabel("")
    barra_color(fig, ejes, vmin, vmax)
    guardar(fig, "Imagen 12 - Hibrido segun beta y peso del contenido")


def imagen_13():
    fp = pd.read_csv(RESULTADOS / "busqueda_frio_precisos.csv").sort_values("peso_contenido_frio")
    fr = pd.read_csv(RESULTADOS / "busqueda_frio_ruido.csv").sort_values("peso_contenido_frio")
    prom = (fp["puntaje"].values + fr["puntaje"].values) / 2
    x = fp["peso_contenido_frio"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(ANCHO, 3.5), gridspec_kw={"width_ratios": [3, 2], "wspace": 0.3})
    a1.plot(x, fp["puntaje"], marker="o", ms=4.5, color=AZUL, lw=1.8, label="Gustos precisos")
    a1.plot(x, fr["puntaje"], marker="o", ms=4.5, color=NARANJA, lw=1.8, label="Gustos con ruido")
    a1.plot(x, prom, marker="o", ms=5, color=VIOLETA, lw=2.8, label="Promedio (se elige con este)")
    a1.axvline(0.4, color=GRIS, ls="--", lw=1.2)
    a1.text(0.41, a1.get_ylim()[1] - 0.006, "Elegido: 0,4", fontsize=8.5, fontweight="bold", color=TEXTO2)
    a1.set_title("Usuario sin compras")
    a1.set_xlabel("Peso de los géneros favoritos (0 = sólo popularidad)")
    a1.set_ylabel("NDCG@10")
    a1.legend(loc="lower left", fontsize=8)
    a2.plot(x, fp["cobertura"] * 100, marker="o", ms=4.5, color=VERDE, lw=2)
    a2.axvline(0.4, color=GRIS, ls="--", lw=1.2)
    a2.set_title("Cobertura del catálogo")
    a2.set_xlabel("Peso de los géneros favoritos")
    a2.set_ylabel("% del catálogo recomendado")
    guardar(fig, "Imagen 13 - Arranque en frio segun el peso de los generos favoritos")


# ---------- Fase 5: se recalcula el test final con los hiperparámetros elegidos ----------
def calcular_test_final():
    hp = json.load(open(RESULTADOS / "hiperparametros.json", encoding="utf-8"))
    ids_desarrollo, ids_test = ev.separar_test_final(interacciones, proporcion=0.2, semilla=42)
    desarrollo = interacciones[interacciones["user_id"].isin(ids_desarrollo)]
    prueba = interacciones[interacciones["user_id"].isin(ids_test)]
    res_hib = pd.read_csv(RESULTADOS / "busqueda_hibrido.csv")
    hib, hib_als = hp["hibrido"], res_hib[res_hib["colaborativo"] == "als"].iloc[0]

    def contenido():
        return modelos.Contenido(**hp["contenido"])

    finales = {
        "popularidad": modelos.Popularidad(),
        "contenido": contenido(),
        "item_knn": modelos.ItemKNN(**hp["item_knn"]),
        "als": modelos.ALSImplicito(**hp["als"]),
        "hibrido": modelos.Hibrido(colaborativo=modelos.ItemKNN(**hp["item_knn"]), beta=hib["beta"], peso_contenido=hib["peso_contenido"],
                                   contenido=contenido(), peso_contenido_frio=hib["peso_contenido_frio"]),
        "hibrido_als": modelos.Hibrido(colaborativo=modelos.ALSImplicito(**hp["als"]), beta=float(hib_als["beta"]),
                                       peso_contenido=float(hib_als["peso_contenido"]), contenido=contenido(),
                                       peso_contenido_frio=hib["peso_contenido_frio"]),
    }
    for m in finales.values():
        m.entrenar(desarrollo, items)
    por_usuario, cobertura = {}, {}
    for g in (0, 1, 3, 5, 7):
        # el aleatorio se promedia sobre 30 semillas
        corridas = [ev.metricas_por_usuario(modelos.Aleatorio(semilla=s).entrenar(desarrollo, items), prueba, g, 10) for s in range(30)]
        por_usuario[("aleatorio", g)] = pd.concat([d for d, _ in corridas]).groupby(level=0).mean()
        cobertura[("aleatorio", g)] = float(np.mean([c for _, c in corridas]))
        for nombre, m in finales.items():
            por_usuario[(nombre, g)], cobertura[(nombre, g)] = ev.metricas_por_usuario(m, prueba, g, 10)
    # usuario sin compras con géneros favoritos
    escenarios = {"sin géneros": {}, "gustos con ruido": ev.generos_favoritos_simulados(prueba, items, ruido=True),
                  "gustos precisos": ev.generos_favoritos_simulados(prueba, items)}
    frio = {esc: ev.metricas_por_usuario(finales["hibrido"], prueba, 0, 10, atr)[0] for esc, atr in escenarios.items()}
    return por_usuario, cobertura, frio


def mejora_relativa(modelo, base, repeticiones=2000, semilla=0):
    # mejora relativa de la media, con intervalo de confianza por bootstrap
    idx = modelo.index.intersection(base.index)
    a, b = modelo.loc[idx].to_numpy(), base.loc[idx].to_numpy()
    rng = np.random.default_rng(semilla)
    razones = [a[s].mean() / b[s].mean() - 1 for s in (rng.integers(0, len(idx), len(idx)) for _ in range(repeticiones))]
    return a.mean() / b.mean() - 1, *np.percentile(razones, [2.5, 97.5])


def imagen_14(por_usuario):
    gs = (0, 1, 3, 5, 7)
    fig, ax = plt.subplots(figsize=(ANCHO, 4.0))
    for n in ORDEN:
        y = [por_usuario[(n, g)]["ndcg"].mean() for g in gs]
        ax.plot(gs, y, marker="o", ms=4.5, color=COLORES[n], lw=3 if n == "hibrido" else 1.8,
                ls="--" if n in ("aleatorio", "hibrido_als") else "-", label=NOMBRES[n], zorder=3 if n == "hibrido" else 2)
    ax.set_xticks(gs)
    ax.set_title("NDCG@10 en el test final según las compras conocidas")
    ax.set_xlabel("g (compras conocidas del usuario)")
    ax.set_ylabel("NDCG@10")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, columnspacing=1.4, handlelength=2.2)
    guardar(fig, "Imagen 14 - NDCG segun las compras conocidas")


def imagen_15(cobertura):
    cob = {n: np.mean([cobertura[(n, g)] for g in (1, 3, 5, 7)]) * 100 for n in ORDEN}
    fig, ax = plt.subplots(figsize=(ANCHO, 3.5))
    ax.bar(range(len(ORDEN)), [cob[n] for n in ORDEN], color=[COLORES[n] for n in ORDEN], width=0.66)
    for i, n in enumerate(ORDEN):
        ax.text(i, cob[n] + 2, f"{cob[n]:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(ORDEN)), [NOMBRES[n].replace(" (", "\n(") for n in ORDEN], fontsize=8)
    ax.set_ylim(0, 112)
    ax.set_title("Qué parte del catálogo llega a recomendar cada modelo")
    ax.set_ylabel("% de las 100 películas")
    solo_horizontal(ax)
    guardar(fig, "Imagen 15 - Cobertura del catalogo")


def imagen_16(por_usuario, frio):
    casos = [("g = 0\nsin géneros", frio["sin géneros"], 0), ("g = 0\ncon ruido", frio["gustos con ruido"], 0),
             ("g = 0\nprecisos", frio["gustos precisos"], 0)] + [(f"g = {g}", por_usuario[("hibrido", g)], g) for g in (1, 3, 5, 7)]
    datos_barras = []
    for etiqueta, df, g in casos:
        m, lo, hi = mejora_relativa(df["ndcg"], por_usuario[("aleatorio", g)]["ndcg"])
        datos_barras.append((etiqueta, m * 100, (m - lo) * 100, (hi - m) * 100))
    fig, ax = plt.subplots(figsize=(ANCHO, 3.7))
    x = range(len(datos_barras))
    ax.bar(x, [d[1] for d in datos_barras], yerr=[[d[2] for d in datos_barras], [d[3] for d in datos_barras]], color=VIOLETA,
           width=0.62, capsize=4, error_kw=dict(ecolor=TEXTO2, lw=1.2))
    for i, d in enumerate(datos_barras):
        ax.text(i, d[1] + d[3] + 3, f"+{d[1]:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(20, color=NARANJA, lw=1.8, ls="--")
    ax.text(len(datos_barras) - 0.45, 20, "Criterio\n+20%", color=NARANJA, ha="left", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(-0.6, len(datos_barras) + 0.55)
    ax.set_xticks(list(x), [d[0] for d in datos_barras], fontsize=8)
    ax.set_ylim(0, max(d[1] + d[3] for d in datos_barras) + 16)
    ax.set_title("Mejora del híbrido sobre el carrusel aleatorio (NDCG@10)")
    ax.set_ylabel("Mejora (%), con intervalo de confianza del 95%")
    solo_horizontal(ax)
    guardar(fig, "Imagen 16 - Mejora del hibrido sobre el aleatorio")


# ---------- Fase 6 ----------
def caja(ax, x, y, w, h, titulo, detalle, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=color, ec=color))
    ax.text(x + w / 2, y + h * 0.62, titulo, ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax.text(x + w / 2, y + h * 0.27, detalle, ha="center", va="center", color="white", fontsize=8)


def flecha(ax, p1, p2, texto, tx, ty, color=TEXTO2, ha="center"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.4))
    ax.text(tx, ty, texto, ha=ha, va="center", fontsize=8, color=TEXTO)


def numero_en_circulo(ax, x, y, n):
    ax.text(x, y, str(n), ha="center", va="center", fontsize=8, color="white", fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.25", fc=TEXTO, ec="none"))


def imagen_17():
    fig, ax = plt.subplots(figsize=(ANCHO, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    caja(ax, 1, 28, 18, 20, "Visitante", "entra a la web", GRIS)
    caja(ax, 34, 28, 25, 20, "Servidor de la web", "carrusel", AZUL)
    caja(ax, 72, 28, 27, 20, "API recomendador", "híbrido + base SQLite", VIOLETA)
    flecha(ax, (19.5, 42), (33.5, 42), "", 0, 0)
    flecha(ax, (33.5, 34), (19.5, 34), "", 0, 0)
    ax.text(26.5, 46, "visita", ha="center", fontsize=7.8)
    ax.text(26.5, 30, "ve el carrusel", ha="center", fontsize=7.8)
    flecha(ax, (59.5, 44), (71.5, 44), "", 0, 0)
    flecha(ax, (71.5, 38), (59.5, 38), "", 0, 0)
    flecha(ax, (59.5, 32), (71.5, 32), "", 0, 0, color=VIOLETA)
    for y, n in [(48, 1), (41, 2), (29, 3)]:
        numero_en_circulo(ax, 65.5, y, n)
    ax.text(1, 18, "1", fontsize=1, alpha=0)
    pasos = [(1, "GET /user/{id}/recommend?n=10", "la web le pide a la API la lista del usuario"),
             (2, "lista de 10 películas", "la API responde con las recomendadas"),
             (3, "POST /user/{id}/preferences", "cuando el usuario compra o califica una película")]
    for i, (n, llamada, texto) in enumerate(pasos):
        y = 17 - i * 6
        numero_en_circulo(ax, 3, y, n)
        ax.text(6.5, y, llamada, va="center", fontsize=8, fontweight="bold", color=VIOLETA if n == 3 else TEXTO)
        ax.text(52, y, texto, va="center", fontsize=8, color=TEXTO2)
    ax.set_title("Cómo se conecta la web con la API")
    guardar(fig, "Imagen 17 - Integracion con el carrusel")


if __name__ == "__main__":
    t0 = time.time()
    for f in (imagen_1, imagen_2, imagen_3, imagen_4, imagen_5, imagen_6, imagen_7, imagen_8, imagen_9, imagen_10,
              imagen_11, imagen_12, imagen_13, imagen_17):
        f()
    por_usuario, cobertura, frio = calcular_test_final()
    imagen_14(por_usuario)
    imagen_15(cobertura)
    imagen_16(por_usuario, frio)
    print(f"Listo en {time.time() - t0:.0f} segundos. Carpeta: {SALIDA}")
