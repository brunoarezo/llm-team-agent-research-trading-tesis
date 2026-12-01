"""El investigador con celdas asignadas (H3, decisions/0185).

Sin celdas, el prompt tiene que quedar byte a byte igual: es la cola de
comparación del control y del brazo A1.
"""
from __future__ import annotations

import hashlib

import pytest

from team_agent.agents.asignador import Asignada
from team_agent.agents.researcher import build_prompt, run_researcher
from team_agent.schemas.memory import TeamMemory
from tests.agents.test_researcher import LLMFalso, idea, lote, orquestador  # noqa: F401

T = Asignada("tendencia", "4h", "xauusd")
P = Asignada("pares", "1h", "par:fx/fx")
# sha256 del prompt de abajo con el código ANTERIOR a H3 (commit 272b717).
HASH_SIN_CELDAS = "13d01675d5c6c624"


def test_sin_celdas_el_prompt_queda_byte_a_byte(orquestador):
    """Hash del prompt de siempre, calculado antes de tocar el investigador."""
    p = build_prompt(orquestador, TeamMemory(team_name="k"), "2022-01-01", 5,
                     already_proposed=["A"], modo_memoria="v2", terreno="MAPA")
    assert hashlib.sha256(p.encode("utf-8")).hexdigest()[:16] == HASH_SIN_CELDAS


def test_con_celdas_el_prompt_pide_cada_idea_en_su_celda(orquestador):
    p = build_prompt(orquestador, TeamMemory(team_name="k"), "2022-01-01", 2, celdas=[T, P])
    assert "Idea 1: familia tendencia" in p and "xauusd" in p and "marco 4h" in p
    assert "Idea 2: familia pares" in p


def test_la_idea_fuera_de_su_celda_se_descarta_y_la_celda_se_vuelve_a_pedir(orquestador):
    fuera = idea(name="fuera", tipo="mean_reversion", tf="4h")
    dentro = idea(name="dentro", tipo="trend_following", tf="4h")
    llm = LLMFalso(lote(fuera), lote(dentro))
    r = run_researcher(orquestador, TeamMemory(team_name="k"), llm, "2022-01-01",
                       n_ideas=1, celdas=[T])
    assert [i.name for i in r.ideas] == ["dentro"]
    assert r.fuera_de_celda == 1
    assert "Idea 1: familia tendencia" in llm.prompts[1]


def test_cada_idea_aceptada_consume_su_celda(orquestador):
    a = idea(name="a", tipo="trend", tf="4h")
    b = idea(name="b", tipo="pairs_spread", tf="1h", instrumentos=["eurusd", "gbpusd"])
    r = run_researcher(orquestador, TeamMemory(team_name="k"), LLMFalso(lote(b, a)),
                       "2022-01-01", n_ideas=2, celdas=[T, P])
    assert {i.name for i in r.ideas} == {"a", "b"}
    assert r.fuera_de_celda == 0 and r.celdas_sin_cubrir == []


def test_una_celda_que_nunca_se_cumple_queda_registrada(orquestador):
    fuera = idea(name="fuera", tipo="mean_reversion", tf="4h")
    r = run_researcher(orquestador, TeamMemory(team_name="k"), LLMFalso(lote(fuera)),
                       "2022-01-01", n_ideas=1, celdas=[T])
    assert r.ideas == [] and r.celdas_sin_cubrir == [T]


def test_las_celdas_deben_ser_tantas_como_las_ideas(orquestador):
    with pytest.raises(ValueError):
        run_researcher(orquestador, TeamMemory(team_name="k"), LLMFalso(lote()),
                       "2022-01-01", n_ideas=2, celdas=[T])
