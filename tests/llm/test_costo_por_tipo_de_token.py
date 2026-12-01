"""El costo se guarda por tipo de token y en dólares (decisions/0183, 0185).

`input_tokens` suma tokens nuevos, escritos en caché y leídos de caché, que
tienen precios muy distintos: con esa suma sola no se puede calcular el costo.
Se guardan por separado, junto con el `total_cost_usd` que informa el CLI.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from team_agent.llm.claude_cli import ClaudeCliClient
from team_agent.llm.client import LLMConfig, Usage, ultimo_detalle
from team_agent.llm.contabilidad import Contable, Libro
from team_agent.persistence.db import connect, init_db
from team_agent.persistence.session_io import abrir_sesion, guardar_costes


def _respuesta(costo=0.0123):
    return json.dumps({
        "result": "hola", "is_error": False, "total_cost_usd": costo,
        "usage": {"input_tokens": 2, "cache_creation_input_tokens": 7000,
                  "cache_read_input_tokens": 31000, "output_tokens": 40}})


@pytest.fixture
def cliente(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/claude")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, _respuesta(), ""))
    return ClaudeCliClient("claude-opus-5", LLMConfig(timeout_seconds=120))


def test_el_cli_declara_el_detalle_de_la_llamada(cliente):
    cliente.complete("p")
    d = ultimo_detalle()
    assert d == {"fresh_input_tokens": 2, "cache_creation_tokens": 7000,
                 "cache_read_tokens": 31000, "cost_usd": pytest.approx(0.0123)}
    # La suma de siempre no cambia: es la que comparan H1 y el control.
    assert cliente.usage.input_tokens == 38002


def test_el_libro_reparte_el_detalle_por_rol(cliente):
    libro = Libro()
    Contable(cliente, "coder", libro).complete("p")
    Contable(cliente, "coder", libro).complete("p")
    g = libro.por_rol()["coder"]
    assert (g.fresh_input_tokens, g.cache_creation_tokens, g.cache_read_tokens) == (4, 14000, 62000)
    assert g.cost_usd == pytest.approx(0.0246)
    assert libro.total().cost_usd == pytest.approx(0.0246)


def test_un_cliente_sin_detalle_no_hereda_el_de_la_llamada_anterior(cliente):
    class SinDetalle:
        usage = Usage()
        model = "x"
        def complete(self, prompt):
            self.usage.add(10, 5)
            return "ok"
    libro = Libro()
    Contable(cliente, "coder", libro).complete("p")
    Contable(SinDetalle(), "critico", libro).complete("p")
    g = libro.por_rol()["critico"]
    assert (g.cache_read_tokens, g.cost_usd) == (0, 0.0)


def test_session_costs_guarda_las_columnas_nuevas(cliente, tmp_path):
    conn = init_db(tmp_path / "experiment.db")
    libro = Libro()
    Contable(cliente, "coder", libro).complete("p")
    sid = abrir_sesion(conn, "claude-cli", 1, "sha", {"coder": "claude-opus-5"}, 23, "broker")
    guardar_costes(conn, sid, "claude-cli", 1, libro, {"coder": "claude-opus-5"})
    r = conn.execute("select input_tokens, fresh_input_tokens, cache_creation_tokens,"
                     " cache_read_tokens, cost_usd from session_costs").fetchone()
    assert tuple(r) == (38002, 2, 7000, 31000, pytest.approx(0.0123))


def test_la_migracion_agrega_las_columnas_a_una_base_vieja(tmp_path):
    import sqlite3
    from team_agent.persistence.db import check_schema
    from team_agent.scripts.migrar_h3 import migrar
    ruta = tmp_path / "experiment.db"
    vieja = sqlite3.connect(ruta)
    vieja.execute("CREATE TABLE session_costs (id TEXT PRIMARY KEY, session_id TEXT NOT NULL,"
                  " team TEXT NOT NULL, session_num INTEGER NOT NULL, role TEXT NOT NULL,"
                  " model TEXT, calls INTEGER, failures INTEGER, input_tokens INTEGER,"
                  " output_tokens INTEGER, seconds REAL)")
    vieja.commit(); vieja.close()
    migrar(ruta)
    migrar(ruta)   # idempotente
    assert "session_costs" not in check_schema(connect(ruta))
