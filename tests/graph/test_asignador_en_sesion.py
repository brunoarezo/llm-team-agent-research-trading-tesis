"""El asignador dentro de la sesión (H3, decisions/0185).

Con `asignador="thompson"` la sesión sortea una celda por idea antes del
investigador; con `ninguno` el investigador no recibe celdas y la sesión es la de
siempre (control y A1).
"""
from __future__ import annotations

import json

import pytest

from team_agent.agents.terreno import Celda, MapaTerreno
from team_agent.graph import session as ses
from team_agent.persistence.db import init_db
from team_agent.persistence.session_io import abrir_sesion, anotar_asignador
from team_agent.schemas.memory import TeamMemory
from tests.graph.test_memoria_entre_sesiones import _idea, _Proveedor

MAPA = MapaTerreno(team="claude-cli", hasta_sesion=420, celdas=(
    Celda("tendencia", "4h", "ndx", 100, 20, 80, 0, 0),
    Celda("pares", "1h", "par:fx/fx", 300, 3, 297, 0, 0)))


@pytest.fixture
def entorno(monkeypatch):
    vistos = {}

    def investigador(*a, **k):
        vistos["celdas"] = k.get("celdas")
        return type("R", (), {"ideas": [_idea("A"), _idea("B")], "duplicates_dropped": 0,
                              "similar_to_vetoed": 0, "off_universe_dropped": 0,
                              "web_ratio": 0.5, "format_failures": 0,
                              "fuera_de_celda": 1, "celdas_sin_cubrir": []})()

    def caida(idea, *a, **k):
        o = ses.StrategyOutcome(idea=idea, strategy_id="MEAN_eurusd_4h_abcd1234")
        o.dropped_at, o.reason = ses.DROPPED_AT_OPTIMIZER, "x"
        return o

    monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
        "B", (), {"mode": "exploration", "focus_hint": "-"})())
    monkeypatch.setattr(ses, "run_researcher", investigador)
    monkeypatch.setattr(ses, "_process_idea", caida)
    monkeypatch.setattr(ses, "terreno_de_la_sesion", lambda *a, **k: (MAPA, "MAPA"))
    return vistos


def _correr(asignador, n=7):
    return ses.run_session("claude-cli", n, TeamMemory(team_name="claude-cli"),
                           ses.TeamClients(*[object()] * 6), _Proveedor(), n_ideas=2,
                           modo_memoria="v2", asignador=asignador)


def test_sin_asignador_el_investigador_no_recibe_celdas(entorno):
    r = _correr("ninguno")
    assert entorno["celdas"] is None
    assert r.celdas_asignadas == []


def test_con_thompson_recibe_una_celda_por_idea_y_es_reproducible(entorno):
    r = _correr("thompson")
    assert len(entorno["celdas"]) == 2
    assert r.celdas_asignadas == entorno["celdas"]
    assert r.fuera_de_celda == 1
    assert _correr("thompson").celdas_asignadas == r.celdas_asignadas


def test_thompson_sin_mapa_no_corre(entorno, monkeypatch):
    """Sin mapa no hay asignador: correr igual sería una sesión de A1 anotada como A2."""
    monkeypatch.setattr(ses, "terreno_de_la_sesion", lambda *a, **k: (None, None))
    with pytest.raises(RuntimeError):
        _correr("thompson")
    assert "celdas" not in entorno


def test_un_asignador_desconocido_no_corre(entorno):
    with pytest.raises(ValueError):
        _correr("lider")


def test_la_sesion_anota_el_asignador_y_sus_celdas(tmp_path):
    conn = init_db(tmp_path / "experiment.db")
    sid = abrir_sesion(conn, "claude-cli", 421, "sha", {}, 20, "broker",
                       memory_mode="v2", asignador="thompson")
    anotar_asignador(conn, sid, [("tendencia", "4h", "ndx")], fuera_de_celda=2,
                     sin_cubrir=[])
    fila = conn.execute("select asignador, celdas_asignadas from sessions").fetchone()
    assert fila["asignador"] == "thompson"
    assert json.loads(fila["celdas_asignadas"]) == {
        "celdas": [["tendencia", "4h", "ndx"]], "fuera_de_celda": 2, "sin_cubrir": []}


def test_por_defecto_la_sesion_queda_sin_asignador(tmp_path):
    conn = init_db(tmp_path / "experiment.db")
    abrir_sesion(conn, "claude-cli", 1, "sha", {}, 20, "broker")
    assert conn.execute("select asignador from sessions").fetchone()[0] == "ninguno"


def test_la_migracion_agrega_las_columnas_de_sesion(tmp_path):
    import sqlite3

    from team_agent.persistence.db import check_schema, connect
    from team_agent.scripts.migrar_h3 import migrar
    ruta = tmp_path / "experiment.db"
    init_db(ruta).close()
    c = sqlite3.connect(ruta)
    c.execute("ALTER TABLE sessions DROP COLUMN asignador")
    c.execute("ALTER TABLE sessions DROP COLUMN celdas_asignadas")
    c.execute("INSERT INTO sessions (id, team, session_num, started_at, config_sha)"
              " VALUES ('x', 'claude-cli', 1, 'hoy', 'sha')")
    c.commit(); c.close()
    assert migrar(ruta) == {}
    assert connect(ruta).execute("select asignador from sessions").fetchone()[0] == "ninguno"
