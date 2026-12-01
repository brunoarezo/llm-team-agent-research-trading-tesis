"""Qué estrategias entran al port.

La lista sale de la base, nunca escrita a mano: "ya pasaron la validación" es
`strategies.status = 'ACTIVE'`, y una lista manual se desincroniza en cuanto se
aprueba o se veta una más.
"""

from __future__ import annotations

import json

import pytest

from team_agent.persistence.db import init_db
from team_agent.mt5.seleccion import Aprobada, aprobadas


def _inserta(conn, **campos):
    base = {
        "id": "MEAN_sp500_4h_abc12345",
        "idea_id": "idea-1",
        "team": "kimi",
        "session_num": 7,
        "name": "Pullback RSI(2)",
        "symbol": "sp500",
        "timeframe": "4h",
        "status": "ACTIVE",
        "code_file": "strategies/code/kimi/MEAN_sp500_4h_abc12345.py",
        "param_space": json.dumps({"trend_len": [50, 300, "int"]}),
        "best_params": json.dumps({"trend_len": 218, "oversold": 14}),
        "created_at": "2026-08-01T00:00:00",
        "config_sha": "deadbeef",
    }
    base.update(campos)
    columnas = ", ".join(base)
    marcas = ", ".join("?" * len(base))
    conn.execute(f"INSERT INTO strategies ({columnas}) VALUES ({marcas})", tuple(base.values()))
    conn.commit()


@pytest.fixture
def base(tmp_path):
    conn = init_db(tmp_path / "experiment.db")
    yield conn, tmp_path
    conn.close()


class TestFiltrado:
    def test_solo_las_activas(self, base):
        conn, raiz = base
        _inserta(conn, id="ACTIVA_sp500_4h_1", status="ACTIVE")
        _inserta(conn, id="DORMIDA_sp500_4h_2", status="DORMANT")
        _inserta(conn, id="VETADA_sp500_4h_3", status="VETOED")

        assert [a.id for a in aprobadas(conn, raiz)] == ["ACTIVA_sp500_4h_1"]

    def test_sin_aprobadas_devuelve_lista_vacia(self, base):
        conn, raiz = base
        _inserta(conn, status="VETOED")
        assert aprobadas(conn, raiz) == []


class TestCampos:
    def test_los_parametros_llegan_como_diccionario(self, base):
        conn, raiz = base
        _inserta(conn, best_params=json.dumps({"trend_len": 218, "max_hold": 14}))

        a = aprobadas(conn, raiz)[0]
        assert a.params == {"trend_len": 218, "max_hold": 14}

    def test_la_ruta_del_codigo_se_resuelve_contra_la_raiz(self, base):
        conn, raiz = base
        _inserta(conn, code_file="strategies/code/kimi/x.py")

        a = aprobadas(conn, raiz)[0]
        assert a.code_file == raiz / "strategies" / "code" / "kimi" / "x.py"

    def test_acepta_la_ruta_con_separadores_de_windows(self, base):
        """La base guarda `strategies\\code\\kimi\\x.py`: así se escribió."""
        conn, raiz = base
        _inserta(conn, code_file="strategies\\code\\kimi\\x.py")

        a = aprobadas(conn, raiz)[0]
        assert a.code_file == raiz / "strategies" / "code" / "kimi" / "x.py"


class TestParesFueraDeAlcance:
    """decisions/0059 los deja fuera; el filtro tiene que ser mecánico."""

    def test_un_par_no_entra_en_la_lista(self, base):
        conn, raiz = base
        _inserta(conn, id="PAIR_ndx-sp500_1h_9", symbol="ndx-sp500")
        assert aprobadas(conn, raiz) == []

    def test_pero_se_puede_pedir_verlos(self, base):
        conn, raiz = base
        _inserta(conn, id="PAIR_ndx-sp500_1h_9", symbol="ndx-sp500")

        todos = aprobadas(conn, raiz, incluir_pares=True)
        assert len(todos) == 1
        assert todos[0].es_par


class TestDatosCorruptos:
    """Fallar ruidosamente: un port sobre parámetros equivocados no se nota."""

    def test_sin_best_params_es_error(self, base):
        conn, raiz = base
        _inserta(conn, best_params=None)
        with pytest.raises(ValueError, match="best_params"):
            aprobadas(conn, raiz)

    def test_best_params_vacio_es_error(self, base):
        conn, raiz = base
        _inserta(conn, best_params=json.dumps({}))
        with pytest.raises(ValueError, match="best_params"):
            aprobadas(conn, raiz)

    def test_best_params_ilegible_es_error(self, base):
        conn, raiz = base
        _inserta(conn, best_params="{no es json")
        with pytest.raises(ValueError, match="best_params"):
            aprobadas(conn, raiz)

    def test_timeframe_no_soportado_es_error(self, base):
        conn, raiz = base
        _inserta(conn, timeframe="1d")
        with pytest.raises(ValueError, match="[Tt]imeframe"):
            aprobadas(conn, raiz)


class TestIdentidad:
    def test_el_nombre_del_ea_es_valido_para_mql5(self, base):
        """MetaEditor no compila nombres con guiones ni acentos."""
        conn, raiz = base
        _inserta(conn, id="MEAN_sp500_4h_abc12345", name="Pullback RSI(2) — Connors")

        a = aprobadas(conn, raiz)[0]
        assert a.nombre_ea.isidentifier()
        assert a.nombre_ea.isascii()
