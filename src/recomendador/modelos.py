# los modelos de recomendación que probamos
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

RATING_NEUTRO = 2.75  # usamos 2.75 porque es el punto medio de la escala 0.5 a 5


# armamos dos tablas usuario x película: una de compras (0 o 1) y otra de notas
def matriz_interacciones(interacciones, n_items):
    posicion = {}
    for i, usuario in enumerate(sorted(interacciones["user_id"].unique())):
        posicion[usuario] = i
    compras = np.zeros((len(posicion), n_items))
    notas = np.zeros((len(posicion), n_items))
    filas = interacciones["user_id"].map(posicion).to_numpy()
    columnas = interacciones["item_id"].to_numpy() - 1
    compras[filas, columnas] = 1.0
    notas[filas, columnas] = interacciones["rating"].fillna(0).to_numpy()
    return compras, notas


# pasamos los números a la escala de 0 a 1
def escalar(v):
    minimo = float(np.min(v))
    maximo = float(np.max(v))
    if maximo - minimo < 1e-12:
        return np.zeros_like(v)
    return (v - minimo) / (maximo - minimo)


# sin nota vale 1, si no la nota dividida 2.75
def peso_rating(rating):
    if rating is None or np.isnan(rating):
        return 1.0
    return float(rating) / RATING_NEUTRO


# lo que tienen en común todos los modelos
class Recomendador:
    nombre = "base"

    def entrenar(self, interacciones, items):
        self.n_items = len(items)
        return self

    # un puntaje por película, cada modelo lo calcula a su manera
    def puntajes(self, historial, atributos=None):
        raise NotImplementedError

    # las n con más puntaje que el usuario todavía no compró
    def recomendar(self, historial, atributos=None, n=10):
        puntos = np.asarray(self.puntajes(historial, atributos or {}), dtype=float)
        posibles = [i for i in range(self.n_items) if i + 1 not in historial]
        # de mayor a menor; si empatan queda primero el id más chico
        posibles.sort(key=lambda i: -puntos[i])
        return [i + 1 for i in posibles[:max(n, 0)]]


# películas al azar, como el carrusel de ahora
class Aleatorio(Recomendador):
    nombre = "aleatorio"

    def __init__(self, semilla=0):
        self.azar = np.random.default_rng(semilla)

    def puntajes(self, historial, atributos=None):
        return self.azar.random(self.n_items)


# recomienda lo más comprado, igual para todos
class Popularidad(Recomendador):
    nombre = "popularidad"

    def entrenar(self, interacciones, items):
        super().entrenar(interacciones, items)
        conteo = interacciones.groupby("item_id").size().reindex(items["id"], fill_value=0)
        self.ventas = conteo.to_numpy(dtype=float)
        return self

    def puntajes(self, historial, atributos=None):
        return self.ventas


def separar_tags(texto):
    return [t for t in texto.split("|") if t]


# basado en contenido: compara géneros, etiquetas y década con el coseno
class Contenido(Recomendador):
    nombre = "contenido"

    def __init__(self, peso_generos=1.0, peso_tags=0.5, peso_decada=0.3):
        self.peso_generos = peso_generos
        self.peso_tags = peso_tags
        self.peso_decada = peso_decada

    def entrenar(self, interacciones, items):
        super().entrenar(interacciones, items)
        todos = set()
        for texto in items["generos"]:
            for genero in texto.split("|"):
                if genero and genero != "(no genres listed)":
                    todos.add(genero)
        self.generos = sorted(todos)
        self.n_gen = len(self.generos)

        # una columna por género
        tabla_generos = np.zeros((len(items), self.n_gen))
        for fila, texto in enumerate(items["generos"]):
            for genero in texto.split("|"):
                if genero in self.generos:
                    tabla_generos[fila, self.generos.index(genero)] = 1.0

        # etiquetas con TF-IDF
        textos = items["tags"].fillna("").tolist()
        tabla_tags = np.zeros((len(items), 0))
        if any(textos):
            tfidf = TfidfVectorizer(tokenizer=separar_tags, token_pattern=None, lowercase=True, min_df=2)
            tabla_tags = normalize(tfidf.fit_transform(textos).toarray())

        # una columna por década
        decadas = sorted({(anio // 10) * 10 for anio in items["anio"].dropna().astype(int)})
        tabla_decadas = np.zeros((len(items), len(decadas)))
        for fila, anio in enumerate(items["anio"]):
            if not np.isnan(anio):
                tabla_decadas[fila, decadas.index((int(anio) // 10) * 10)] = 1.0

        self.X = np.hstack([
            self.peso_generos * normalize(tabla_generos),
            self.peso_tags * tabla_tags,
            self.peso_decada * tabla_decadas,
        ])
        self.Xn = normalize(self.X)
        return self

    # armamos un vector con los gustos, o None si no sabemos nada
    def perfil(self, historial, atributos):
        if historial:
            posiciones = [i - 1 for i in historial]
            pesos = []
            for rating in historial.values():
                if rating is None:
                    pesos.append(1.0)
                else:
                    pesos.append(peso_rating(rating) - 1.0)
            pesos = np.array(pesos)
            # si todas las notas son neutras usamos peso 1
            if np.allclose(pesos, 0):
                pesos = np.ones_like(pesos)
            return pesos @ self.Xn[posiciones]

        favoritos = (atributos or {}).get("generos_favoritos") or []
        vector = np.zeros(self.X.shape[1])
        for genero in favoritos:
            if genero in self.generos:
                vector[self.generos.index(genero)] = 1.0
        if not vector.any():
            return None
        return vector

    def puntajes(self, historial, atributos=None):
        perfil = self.perfil(historial, atributos)
        if perfil is None or not np.any(perfil):
            return np.zeros(self.n_items)
        return self.Xn @ (perfil / (np.linalg.norm(perfil) + 1e-12))


# filtro colaborativo basado en vecindario, item-based: dos películas son parecidas si las compran los mismos usuarios
class ItemKNN(Recomendador):
    nombre = "item_knn"

    def __init__(self, k=30, usar_rating=True):
        self.k = k
        self.usar_rating = usar_rating

    def entrenar(self, interacciones, items):
        super().entrenar(interacciones, items)
        compras, _ = matriz_interacciones(interacciones, self.n_items)
        columnas = normalize(compras, axis=0)
        similitud = columnas.T @ columnas
        np.fill_diagonal(similitud, 0.0)
        if self.k < self.n_items - 1:
            # de cada película dejamos sólo sus k más parecidas
            minimo = -np.sort(-similitud, axis=0)[self.k - 1]
            similitud = np.where(similitud >= minimo[None, :], similitud, 0.0)
        self.similitud = similitud
        return self

    def puntajes(self, historial, atributos=None):
        if not historial:
            return np.zeros(self.n_items)
        posiciones = np.array([i - 1 for i in historial])
        if self.usar_rating:
            pesos = np.array([peso_rating(rating) for rating in historial.values()])
        else:
            pesos = np.ones(len(historial))
        return self.similitud[:, posiciones] @ pesos


# filtro colaborativo basado en modelo: factorización de matrices, resume usuarios y películas en pocos factores
class ALSImplicito(Recomendador):
    nombre = "als"

    def __init__(self, factores=16, reg=0.1, alpha=10.0, iteraciones=15, semilla=0):
        self.factores = factores
        self.reg = reg
        self.alpha = alpha
        self.iteraciones = iteraciones
        self.semilla = semilla

    # calculamos un lado (usuarios o películas) y dejamos fijo el otro
    def _resolver(self, fijos, producto, posiciones, confianzas):
        A = producto + self.reg * np.eye(self.factores)
        b = np.zeros(self.factores)
        for j, c in zip(posiciones, confianzas):
            y = fijos[j]
            A += (c - 1.0) * np.outer(y, y)
            b += c * y
        return np.linalg.solve(A, b)

    def entrenar(self, interacciones, items):
        super().entrenar(interacciones, items)
        compras, notas = matriz_interacciones(interacciones, self.n_items)
        azar = np.random.default_rng(self.semilla)
        n_usuarios = compras.shape[0]
        # usamos confianza 1 + alpha * peso, así lo comprado pesa más
        confianza = 1.0 + self.alpha * np.where(notas > 0, notas / RATING_NEUTRO, compras)
        usuarios = azar.normal(0, 0.01, (n_usuarios, self.factores))
        peliculas = azar.normal(0, 0.01, (self.n_items, self.factores))
        por_usuario = [np.nonzero(compras[u])[0] for u in range(n_usuarios)]
        por_pelicula = [np.nonzero(compras[:, i])[0] for i in range(self.n_items)]

        # vamos alternando: primero usuarios, después películas
        for _ in range(self.iteraciones):
            producto = peliculas.T @ peliculas
            for u in range(n_usuarios):
                usuarios[u] = self._resolver(peliculas, producto, por_usuario[u], confianza[u, por_usuario[u]])
            producto = usuarios.T @ usuarios
            for i in range(self.n_items):
                peliculas[i] = self._resolver(usuarios, producto, por_pelicula[i], confianza[por_pelicula[i], i])

        self.peliculas = peliculas
        self.producto = peliculas.T @ peliculas
        return self

    # para un usuario nuevo calculamos su vector sin volver a entrenar
    def vector_usuario(self, historial):
        posiciones = [i - 1 for i in historial]
        confianzas = [1.0 + self.alpha * peso_rating(rating) for rating in historial.values()]
        return self._resolver(self.peliculas, self.producto, posiciones, confianzas)

    def puntajes(self, historial, atributos=None):
        if not historial:
            return np.zeros(self.n_items)
        return self.peliculas @ self.vector_usuario(historial)


# mezcla popularidad, contenido y colaborativo según cuántas compras tiene el usuario
class Hibrido(Recomendador):
    nombre = "hibrido"

    def __init__(self, colaborativo=None, beta=3.0, peso_contenido=0.5, contenido=None, peso_contenido_frio=None):
        self.colaborativo = colaborativo or ItemKNN()
        self.popularidad = Popularidad()
        self.contenido = contenido or Contenido()
        self.beta = beta
        self.peso_contenido = peso_contenido
        # para el que no compró nada usamos otro peso, lo probamos en la fase 4
        self.peso_contenido_frio = peso_contenido_frio

    def entrenar(self, interacciones, items):
        super().entrenar(interacciones, items)
        self.colaborativo.entrenar(interacciones, items)
        self.popularidad.entrenar(interacciones, items)
        self.contenido.entrenar(interacciones, items)
        return self

    def _peso_del_contenido(self, compras):
        if compras == 0 and self.peso_contenido_frio is not None:
            return self.peso_contenido_frio
        return self.peso_contenido

    # cuánto pesa cada parte, para mostrarlo en la demo
    def pesos(self, historial, atributos=None):
        compras = len(historial)
        contenido = self._peso_del_contenido(compras)
        if not np.any(self.contenido.puntajes(historial, atributos)):
            contenido = 0.0
        if compras == 0:
            return {"colaborativo": 0.0, "popularidad": 1 - contenido, "contenido": contenido}
        w = compras / (compras + self.beta)
        return {"colaborativo": w, "popularidad": (1 - w) * (1 - contenido), "contenido": (1 - w) * contenido}

    def puntajes(self, historial, atributos=None):
        compras = len(historial)
        populares = escalar(self.popularidad.puntajes(historial, atributos))
        parecidas = self.contenido.puntajes(historial, atributos)
        peso = self._peso_del_contenido(compras)
        base = populares
        if np.any(parecidas):
            base = (1 - peso) * populares + peso * escalar(parecidas)
        if compras == 0:
            return base
        # el colaborativo pesa más cuantas más compras hay
        w = compras / (compras + self.beta)
        return w * escalar(self.colaborativo.puntajes(historial, atributos)) + (1 - w) * base


# dejamos los valores que salieron de la fase 4 (resultados/hiperparametros.json)
HIPERPARAMETROS_FINALES = {
    "k": 75,
    "usar_rating": True,
    "beta": 0.5,
    "peso_contenido": 0.25,
    "peso_contenido_frio": 0.4,
    "peso_generos": 1.0,
    "peso_tags": 0.5,
    "peso_decada": 1.0,
}


# el híbrido con los valores que elegimos
def hibrido_final():
    valores = HIPERPARAMETROS_FINALES
    colaborativo = ItemKNN(k=valores["k"], usar_rating=valores["usar_rating"])
    contenido = Contenido(peso_generos=valores["peso_generos"], peso_tags=valores["peso_tags"],
                          peso_decada=valores["peso_decada"])
    return Hibrido(colaborativo=colaborativo, beta=valores["beta"], peso_contenido=valores["peso_contenido"],
                   contenido=contenido, peso_contenido_frio=valores["peso_contenido_frio"])
