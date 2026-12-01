"""Procesar las ideas en paralelo no debe cambiar ningún resultado.

El Coder es el 72-88% del tiempo de una sesión y son minutos de modelo
razonando, así que la única palanca de velocidad es hacer varias ideas a la vez.
Eso solo es aceptable si la concurrencia es **puramente operativa**: mismos
resultados, mismo orden, mismos conteos.

Lo que se fija aquí es justo lo que la concurrencia puede romper.
"""

from __future__ import annotations

import threading
import time

import pandas as pd
import pytest

from team_agent.config.settings import MAX_IDEAS_EN_PARALELO
from team_agent.graph import session as ses
from team_agent.schemas.memory import TeamMemory
from team_agent.schemas.strategy import StrategyIdea


def _idea(nombre: str) -> StrategyIdea:
    return StrategyIdea(
        name=nombre, source="self-generated", type="momentum",
        rationale="da igual", entry_condition="entra", exit_condition="sale",
        instruments=["xauusd"], timeframe="1h", risk_profile="moderate",
        regime_fit=["bull"],
        param_hints={},
    )


class _Split:
    """Lo mínimo que `run_session` toca del split."""

    def __init__(self):
        idx = pd.date_range("2018-01-01", periods=10, freq="h")
        self.in_sample = pd.DataFrame({"close": range(10)}, index=idx)
        self.out_of_sample = pd.DataFrame({"close": range(10)}, index=idx)
        self.cut = idx[5]


class _Proveedor:
    def get(self, symbol, timeframe):
        return _Split()


@pytest.fixture
def entorno(monkeypatch):
    """Sustituye los roles por dobles: aquí se prueba el runner, no los agentes."""
    ideas = [_idea(f"idea {i}") for i in range(6)]

    monkeypatch.setattr(ses, "run_orchestrator", lambda *a, **k: type(
        "B", (), {"mode": "exploration", "focus_hint": "-"})())
    monkeypatch.setattr(ses, "run_researcher", lambda *a, **k: type(
        "R", (), {"ideas": ideas, "duplicates_dropped": 0, "similar_to_vetoed": 0,
                  "off_universe_dropped": 0, "web_ratio": 0.5,
                  "format_failures": 0})())

    clientes = ses.TeamClients(*[object()] * 6)
    return ideas, clientes


def _corre(monkeypatch, entorno, procesa) -> tuple:
    ideas, clientes = entorno
    monkeypatch.setattr(ses, "_process_idea", procesa)
    memoria = TeamMemory(team_name="kimi")
    r = ses.run_session("kimi", 1, memoria, clientes, _Proveedor(), n_ideas=len(ideas))
    return r, memoria


def test_los_resultados_salen_en_orden_de_idea_no_de_finalizacion(monkeypatch, entorno):
    """El resultado más rápido no puede colarse delante del más lento."""
    ideas, _ = entorno

    def procesa(idea, *a, n=1, total=1, **k):
        # La primera idea tarda más que todas las demás: si el orden dependiera
        # de la finalización, acabaría la última de la lista.
        time.sleep(0.05 if n == 1 else 0.0)
        return ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")

    r, _ = _corre(monkeypatch, entorno, procesa)
    assert [o.idea.name for o in r.outcomes] == [i.name for i in ideas]


def test_los_vetos_se_anotan_en_orden_de_idea(monkeypatch, entorno):
    """La memoria alimenta el prompt de la sesión siguiente.

    Si su orden dependiera de qué hilo termina antes, dos corridas idénticas
    producirían prompts distintos y la sesión 2 dejaría de ser reproducible.
    """
    from datetime import date

    from team_agent.schemas.memory import VetoRecord

    def procesa(idea, *a, n=1, total=1, **k):
        time.sleep(0.04 if n <= 2 else 0.0)  # las primeras, las más lentas
        o = ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")
        o.dropped_at, o.reason = ses.DROPPED_AT_GATES, "vetada"
        o.veto_record = VetoRecord(
            id=f"S{n}", strategy_name=idea.name, strategy_type="momentum",
            idea_signature=f"firma{n}", scope={}, veto_reason="vetada",
            veto_date=date.today(), challenger_verdict=None,
            auto_veto_triggered=True, session_number=1)
        return o

    _, memoria = _corre(monkeypatch, entorno, procesa)
    assert [v.strategy_name for v in memoria.vetoed_strategies] == \
        [f"idea {i}" for i in range(6)]


def test_las_ideas_corren_de_verdad_a_la_vez(monkeypatch, entorno):
    """Si se hubieran quedado en serie, el test anterior pasaría igual."""
    vivos, pico = 0, 0
    lock = threading.Lock()

    def procesa(idea, *a, n=1, total=1, **k):
        nonlocal vivos, pico
        with lock:
            vivos += 1
            pico = max(pico, vivos)
        time.sleep(0.05)
        with lock:
            vivos -= 1
        return ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")

    _corre(monkeypatch, entorno, procesa)
    assert pico > 1, "las ideas se procesaron en serie"
    assert pico <= MAX_IDEAS_EN_PARALELO, \
        f"{pico} a la vez supera el limite de {MAX_IDEAS_EN_PARALELO}"


def test_los_conteos_finales_no_dependen_de_la_concurrencia(monkeypatch, entorno):
    def procesa(idea, *a, n=1, total=1, **k):
        o = ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")
        if n % 2:
            o.approved = True
        else:
            o.dropped_at, o.reason = ses.DROPPED_AT_CODER, "no compila"
        return o

    r, memoria = _corre(monkeypatch, entorno, procesa)
    assert len(r.approved) == 3
    assert r.dropped_at(ses.DROPPED_AT_CODER) == 3
    assert r.ideas_generated == 6
    assert memoria.total_approved == 3


def test_una_idea_que_revienta_no_tumba_la_sesion(monkeypatch, entorno):
    """Un 429 transitorio se llevó veinte ideas y veinticinco minutos.

    Perder una de veinte es mucho mejor que perder veinte (decisions/0047).
    """
    def procesa(idea, *a, n=1, total=1, **k):
        if n == 3:
            raise RuntimeError("429 engine overloaded")
        return ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")

    r, _ = _corre(monkeypatch, entorno, procesa)

    assert len(r.outcomes) == 6, "las demás ideas siguieron"
    assert r.dropped_at(ses.DROPPED_AT_ERROR) == 1


def test_el_error_se_registra_con_su_causa_y_no_se_silencia(monkeypatch, entorno):
    """Un fallo silenciado es un fallo que nadie arregla."""
    def procesa(idea, *a, n=1, total=1, **k):
        if n == 3:
            raise RuntimeError("429 engine overloaded")
        return ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")

    r, _ = _corre(monkeypatch, entorno, procesa)
    perdida = next(o for o in r.outcomes if o.dropped_at == ses.DROPPED_AT_ERROR)
    assert "RuntimeError" in perdida.reason
    assert "429" in perdida.reason


def test_una_perdida_por_infraestructura_NO_cuenta_como_fallo_del_modelo(
        monkeypatch, entorno):
    """Los motivos de caída son la variable con la que se comparan los equipos.

    Contar un 429 como "el Coder no supo escribir el código" metería un dato
    falso sobre el modelo en la variable dependiente (decisions/0038, 0047).
    """
    def procesa(idea, *a, n=1, total=1, **k):
        if n <= 2:
            raise RuntimeError("429 engine overloaded")
        o = ses.StrategyOutcome(idea=idea, strategy_id=f"S{n}")
        o.dropped_at, o.reason = ses.DROPPED_AT_CODER, "no compila"
        return o

    r, _ = _corre(monkeypatch, entorno, procesa)
    assert r.dropped_at(ses.DROPPED_AT_ERROR) == 2
    assert r.dropped_at(ses.DROPPED_AT_CODER) == 4, (
        "las perdidas por infraestructura no deben sumarse al Coder"
    )


def test_si_TODO_revienta_se_ve(monkeypatch, entorno):
    """Un fallo del andamiaje aparece como veinte errores idénticos."""
    def procesa(idea, *a, n=1, total=1, **k):
        raise TypeError("bug nuestro")

    r, _ = _corre(monkeypatch, entorno, procesa)
    assert r.dropped_at(ses.DROPPED_AT_ERROR) == 6
    assert len(r.approved) == 0
