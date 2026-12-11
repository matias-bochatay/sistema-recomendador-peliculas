# lo que usan todas las pruebas
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))


# la API andando con una base nueva, sólo para probar
@pytest.fixture(scope="module")
def cliente(tmp_path_factory):
    ruta = tmp_path_factory.mktemp("db") / "test.db"
    os.environ["RECOMENDADOR_DB"] = str(ruta)
    import construir_bd
    construir_bd.main(ruta)
    from fastapi.testclient import TestClient

    from recomendador.app import app
    with TestClient(app) as c:
        yield c
