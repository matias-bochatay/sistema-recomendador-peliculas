# probamos las métricas y el modelo final
import json
from pathlib import Path

from recomendador import datos, evaluacion, modelos


def test_metricas_con_lista_perfecta():
    m = evaluacion.metricas_usuario([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], {1, 2, 3}, 10)
    assert m["precision"] == 0.3
    assert m["recall"] == 1.0
    assert abs(m["ndcg"] - 1.0) < 1e-9
    assert m["hit_rate"] == 1.0


def test_metricas_sin_aciertos():
    m = evaluacion.metricas_usuario([1, 2, 3], {50, 60}, 3)
    assert m["precision"] == 0 and m["recall"] == 0 and m["ndcg"] == 0 and m["hit_rate"] == 0


def test_test_final_no_comparte_usuarios():
    compras, _, _ = datos.cargar()
    desarrollo, test = evaluacion.separar_test_final(compras)
    total = compras["user_id"].nunique()
    assert not set(desarrollo) & set(test)
    assert len(desarrollo) + len(test) == total
    assert abs(len(test) / total - 0.2) < 0.01


def test_separacion_es_siempre_la_misma():
    compras, _, _ = datos.cargar()
    primera = evaluacion.separar_test_final(compras)
    segunda = evaluacion.separar_test_final(compras)
    assert list(primera[1]) == list(segunda[1])


def test_generos_favoritos_simulados():
    compras, items, _ = datos.cargar()
    favoritos = evaluacion.generos_favoritos_simulados(compras, items)
    assert len(favoritos) == compras["user_id"].nunique()
    todos = {g for texto in items["generos"] for g in texto.split("|")}
    for atributos in favoritos.values():
        elegidos = atributos["generos_favoritos"]
        assert 1 <= len(elegidos) <= 2
        assert set(elegidos) <= todos
        assert "IMAX" not in elegidos


def test_modelo_final_coincide_con_la_fase_4():
    ruta = Path(__file__).resolve().parents[1] / "resultados" / "hiperparametros.json"
    guardados = json.loads(ruta.read_text(encoding="utf-8"))
    final = modelos.HIPERPARAMETROS_FINALES
    assert final["k"] == guardados["item_knn"]["k"]
    assert final["usar_rating"] == guardados["item_knn"]["usar_rating"]
    for nombre in ("beta", "peso_contenido", "peso_contenido_frio"):
        assert final[nombre] == guardados["hibrido"][nombre]
    for nombre in ("peso_generos", "peso_tags", "peso_decada"):
        assert final[nombre] == guardados["contenido"][nombre]


def test_hibrido_final_recomienda_sin_historial():
    compras, items, _ = datos.cargar()
    modelo = modelos.hibrido_final().entrenar(compras, items)
    ids = modelo.recomendar({}, {"generos_favoritos": ["Animation"]}, 10)
    assert len(ids) == 10 and len(set(ids)) == 10
