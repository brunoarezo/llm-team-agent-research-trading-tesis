"""El driver de H3: qué cuenta como sesión limpia y qué brazo corre (decisions/0185)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from team_agent.persistence.db import init_db
from team_agent.persistence.session_io import abrir_sesion

_spec = importlib.util.spec_from_file_location(
    "correr_h3", Path(__file__).resolve().parents[1] / "correr_h3.py")
h3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(h3)


def fila(ideas=23, coder=10, opt=5, gates=5, cerrada=True):
    return {"n_ideas_generated": ideas, "dropped_at_coder": coder, "dropped_at_optimizer": opt,
            "dropped_at_gates": gates, "finished_at": "x" if cerrada else None}


def test_limpia_con_el_criterio_del_control():
    assert h3.es_limpia(fila(), aprobadas=3)               # 23 - 20 - 3 = 0
    assert h3.es_limpia(fila(gates=3), aprobadas=3)        # 23 - 18 - 3 = 2
    assert not h3.es_limpia(fila(gates=2), aprobadas=3)    # 3 ideas perdidas
    assert not h3.es_limpia(fila(ideas=0, coder=0, opt=0, gates=0), aprobadas=0)
    assert not h3.es_limpia(fila(cerrada=False), aprobadas=3)


def test_elige_el_brazo_atrasado_y_a2_si_empatan():
    assert h3.elegir_brazo({"A1": 3, "A2": 3}) == "A2"
    assert h3.elegir_brazo({"A1": 3, "A2": 4}) == "A1"
    n = h3.OBJETIVO
    assert h3.elegir_brazo({"A1": n, "A2": n - 1}) == "A2"
    assert h3.elegir_brazo({"A1": n, "A2": n}) is None


@pytest.fixture
def base(tmp_path):
    conn = init_db(tmp_path / "experiment.db")

    def sesion(n, sha=h3.SHA_ESPERADO, memoria="v2", asignador="thompson"):
        sid = abrir_sesion(conn, "claude-cli", n, sha, {}, 20, "broker",
                           memory_mode=memoria, asignador=asignador)
        conn.execute("UPDATE sessions SET finished_at='x', n_ideas_generated=23,"
                     " dropped_at_coder=23 WHERE id=?", (sid,))
        conn.commit()
    return tmp_path, sesion


def test_solo_cuentan_las_del_brazo_despues_de_la_siembra(base):
    directorio, sesion = base
    sesion(420)                                   # del control: no cuenta
    sesion(421)                                   # cuenta
    sesion(422, sha="otro")                       # otro laboratorio
    sesion(423, asignador="ninguno")              # sesión de A1 en la base de A2
    sesion(424, memoria="completa")
    filas = h3.sesiones_del_brazo(directorio, "thompson")
    assert [f["session_num"] for f in filas if f["limpia"]] == [421]
    assert [f["session_num"] for f in filas] == [421, 422, 423, 424]
