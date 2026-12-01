"""El rol que convierte fracasos en reglas de diseño (decisions/0056)."""
from __future__ import annotations

import json
from datetime import date

import pytest

from team_agent.agents.aprendiz import (
    Caso, build_prompt, casos_desde, contrastar, run_aprendiz)
from team_agent.schemas.memory import ApprovedStrategy, DesignRule, TeamMemory
from team_agent.schemas.strategy import StrategyIdea


class LLMFalso:
    def __init__(self, respuesta):
        self.respuesta = respuesta
        self.prompts = []

    def complete(self, prompt, **kw):
        self.prompts.append(prompt)
        return self.respuesta


def caso(symbol="eurusd", timeframe="4h", nombre="Reversión X", motivo="entorno frágil"):
    return Caso(nombre=nombre, tipo="mean_reversion", symbol=symbol,
                timeframe=timeframe, motivo=motivo, sharpe_ajuste=0.4,
                operaciones_ajuste=80)


def aprobada(symbol="xauusd", timeframe="4h"):
    return ApprovedStrategy(
        id=f"S_{symbol}_{timeframe}", name="Donchian", source="s", type="breakout",
        idea_signature="sig", symbol=symbol, timeframe=timeframe, code="",
        best_params={}, insample_sharpe=1.2, outsample_sharpe=1.67,
        sharpe_ratio=1.67, sortino_ratio=2.0, max_drawdown=-0.17,
        n_trades_is=75, n_trades_oos=71, approved_date=date(2026, 1, 1), status="ACTIVE")


def regla(pattern="p", symbol=None, timeframe=None, kind="sterile"):
    scope = {k: v for k, v in (("symbol", symbol), ("timeframe", timeframe)) if v}
    return DesignRule(kind=kind, pattern=pattern, scope=scope, session_added=1)


def respuesta(reglas):
    return json.dumps({"reglas": reglas})


class TestSoloVeLoQueElResearcherPuedeVer:
    """Si viera qué se aprobó, las reglas serían un canal para meter el tramo
    de evaluación en el prompt del Researcher (decisions/0049, 0056)."""

    def test_el_prompt_no_menciona_las_aprobadas(self):
        memoria = TeamMemory(team_name="kimi", active_strategies=[aprobada()])
        texto = build_prompt([caso()], memoria.design_rules, 3)
        assert "Donchian" not in texto
        assert "1.67" not in texto and "1,67" not in texto

    def test_el_prompt_no_lleva_metricas_del_tramo_de_evaluacion(self):
        """Solo lo medido en el tramo de ajuste. El DSR ya no está prohibido:
        se calcula sobre el ajuste desde decisions/0052 (decisions/0163)."""
        texto = build_prompt([caso()], [], 3)
        for prohibido in ("fuera de muestra", "monkey", "Challenger"):
            assert prohibido.lower() not in texto.lower()

    def test_el_motivo_llega_saneado(self):
        """Un motivo del tramo de evaluación se resume, no se transcribe."""
        idea_ = StrategyIdea(
            name="X", source="s", type="mean_reversion", rationale="r",
            entry_condition="e", exit_condition="s", instruments=["eurusd"],
            timeframe="4h", risk_profile="moderate", regime_fit=["sideways"], param_hints={})

        class O:
            approved = False
            dropped_at = "gates"
            reason = "el edge no sobrevive al doble de costes (Sharpe -0.63)"
            strategy_id = "MEAN_eurusd_4h_abcd1234"
            n_trades_is = 90
            idea = idea_
            sharpe_ajuste = None
            ancho_meseta = None
            sharpe_ajuste_costes_x2 = None
            ratio_coste_expectancy = None
            dsr_ajuste = None

        c = casos_desde([O()])
        assert len(c) == 1
        assert "-0.63" not in c[0].motivo

    def test_un_fallo_del_coder_sin_marca_llega_entero_por_la_etapa(self):
        """Este motivo no calza con ninguna marca de `motivos.py`: si
        `casos_desde` dejara de pasar `etapa=o.dropped_at`, caería a
        OCULTO."""
        from team_agent.graph.session import DROPPED_AT_CODER

        idea_ = StrategyIdea(
            name="X", source="s", type="mean_reversion", rationale="r",
            entry_condition="e", exit_condition="s", instruments=["eurusd"],
            timeframe="4h", risk_profile="moderate", regime_fit=["sideways"], param_hints={})

        class O:
            approved = False
            dropped_at = DROPPED_AT_CODER
            reason = "algo que nadie previó en el coder"
            strategy_id = "MEAN_eurusd_4h_abcd5678"
            n_trades_is = 90
            idea = idea_
            sharpe_ajuste = None
            ancho_meseta = None
            sharpe_ajuste_costes_x2 = None
            ratio_coste_expectancy = None
            dsr_ajuste = None

        c = casos_desde([O()])
        assert len(c) == 1
        assert c[0].motivo == O.reason


class TestElContrasteLoCuentaElSistema:
    def test_el_respaldo_cuenta_los_fracasos_del_ambito(self):
        casos = [caso(symbol="eurusd"), caso(symbol="eurusd"), caso(symbol="gbpusd")]
        r = contrastar([regla(symbol="eurusd")], TeamMemory(team_name="k"), casos)
        assert r[0].n_support == 2

    def test_una_regla_que_habria_vetado_una_aprobada_queda_refutada(self):
        memoria = TeamMemory(team_name="k", active_strategies=[aprobada("xauusd", "4h")])
        r = contrastar([regla(symbol="xauusd", timeframe="4h")], memoria, [caso()])
        assert r[0].n_contradict == 1
        assert r[0].refuted_by_own_base

    def test_una_regla_de_otro_ambito_no_queda_refutada(self):
        memoria = TeamMemory(team_name="k", active_strategies=[aprobada("xauusd", "4h")])
        r = contrastar([regla(symbol="eurusd", timeframe="4h")], memoria, [caso()])
        assert r[0].n_contradict == 0
        assert not r[0].refuted_by_own_base

    def test_el_contraste_no_lo_afirma_el_modelo(self):
        """Aunque el modelo mande números, se recalculan contando casos."""
        llm = LLMFalso(respuesta([
            {"pattern": "la reversión en eurusd 4h no da ventaja", "symbol": "eurusd",
             "timeframe": "4h", "kind": "sterile", "n_support": 99, "n_contradict": 0}]))
        reglas = run_aprendiz([caso(symbol="eurusd", timeframe="4h")],
                              TeamMemory(team_name="k"), llm, session_number=14)
        assert reglas[0].n_support == 1


class TestReglasMalFormadas:
    def test_una_regla_sin_ambito_se_descarta_sin_tumbar_la_sesion(self):
        llm = LLMFalso(respuesta([
            {"pattern": "el momentum no funciona", "symbol": None, "timeframe": None,
             "kind": "sterile"},
            {"pattern": "reversión sin ventaja aquí", "symbol": "eurusd",
             "timeframe": "4h", "kind": "sterile"}]))
        reglas = run_aprendiz([caso()], TeamMemory(team_name="k"), llm, session_number=14)
        assert len(reglas) == 1
        assert reglas[0].scope == {"symbol": "eurusd", "timeframe": "4h"}

    def test_un_kind_inventado_cae_a_sterile(self):
        llm = LLMFalso(respuesta([
            {"pattern": "p", "symbol": "eurusd", "timeframe": None, "kind": "magico"}]))
        assert run_aprendiz([caso()], TeamMemory(team_name="k"), llm, 14)[0].kind == "sterile"

    def test_sin_fracasos_no_pide_nada(self):
        llm = LLMFalso(respuesta([]))
        assert run_aprendiz([], TeamMemory(team_name="k"), llm, 14) == []
        assert not llm.prompts, "no debería llamar al modelo sin casos"

    def test_una_respuesta_ilegible_no_tumba_la_sesion(self):
        assert run_aprendiz([caso()], TeamMemory(team_name="k"),
                            LLMFalso("no pienso responder JSON"), 14) == []


class TestNoEscribeReglasEnPositivo:
    def test_el_prompt_lo_prohibe_explicitamente(self):
        """No ve estrategias que hayan prosperado: afirmar en positivo sería
        inventar."""
        texto = build_prompt([caso()], [], 3)
        assert "Reglas sobre lo que **sí** funciona" in texto

    def test_las_reglas_vigentes_se_le_muestran_para_no_repetirlas(self):
        vig = [regla(pattern="ya existe esta", symbol="eurusd")]
        assert "ya existe esta" in build_prompt([caso()], vig, 3)

    def test_una_vigente_refutada_se_le_muestra_marcada(self):
        vig = [regla(pattern="refutada", symbol="xauusd").model_copy(
            update={"n_contradict": 1})]
        assert "[ya refutada por la propia base]" in build_prompt([caso()], vig, 3)


class TestUnaReglaNecesitaEvidencia:
    """La sesión 4 admitió una regla sobre metales y crudo acotada a xauusd 4h
    sin que ninguno de los 23 fracasos cayera en ese ámbito. Una regla que no
    respalda ni un caso no es una generalización, es una conjetura
    (decisions/0070)."""

    def test_se_descarta_la_que_ningun_fracaso_respalda(self):
        llm = LLMFalso(respuesta([
            {"pattern": "nada funciona ahí", "symbol": "gdaxi", "timeframe": "4h",
             "kind": "sterile"}]))
        assert run_aprendiz([caso(symbol="eurusd", timeframe="4h")],
                            TeamMemory(team_name="k"), llm, 14) == []

    def test_entra_la_que_si_lo_respalda(self):
        llm = LLMFalso(respuesta([
            {"pattern": "nada funciona ahí", "symbol": "eurusd", "timeframe": "4h",
             "kind": "sterile"}]))
        reglas = run_aprendiz([caso(symbol="eurusd", timeframe="4h")],
                              TeamMemory(team_name="k"), llm, 14)
        assert len(reglas) == 1 and reglas[0].n_support == 1


class TestElAmbitoNoPuedeSerMasAnchoQueLaProsa:
    """Seis de las once reglas de la sesión 4 nombraban instrumentos en el texto
    y se declaraban solo por timeframe, quedando aplicadas a los diecinueve
    instrumentos a esa frecuencia (decisions/0070)."""

    def test_nombra_instrumentos_y_solo_declara_timeframe(self):
        llm = LLMFalso(respuesta([
            {"pattern": "el calendario en usdjpy y gbpusd no da ventaja",
             "symbol": None, "timeframe": "1h", "kind": "sterile"}]))
        assert run_aprendiz([caso(symbol="usdjpy", timeframe="1h")],
                            TeamMemory(team_name="k"), llm, 14) == []

    def test_nombra_instrumentos_y_declara_uno(self):
        llm = LLMFalso(respuesta([
            {"pattern": "el calendario en usdjpy y gbpusd no da ventaja",
             "symbol": "usdjpy", "timeframe": "1h", "kind": "sterile"}]))
        assert len(run_aprendiz([caso(symbol="usdjpy", timeframe="1h")],
                                TeamMemory(team_name="k"), llm, 14)) == 1

    def test_una_regla_sobre_un_timeframe_en_general_sigue_valiendo(self):
        """Si no nombra instrumentos, acotar por timeframe es legítimo."""
        llm = LLMFalso(respuesta([
            {"pattern": "a 15min el retroceso medio no cubre el spread",
             "symbol": None, "timeframe": "15min", "kind": "sterile"}]))
        assert len(run_aprendiz([caso(symbol="eurusd", timeframe="15min")],
                                TeamMemory(team_name="k"), llm, 14)) == 1

    def test_un_par_basta_con_que_coincida_una_pata(self):
        llm = LLMFalso(respuesta([
            {"pattern": "el spread xauusd-xagusd deriva por trimestres",
             "symbol": "xauusd-xagusd", "timeframe": "2h", "kind": "sterile"}]))
        assert len(run_aprendiz([caso(symbol="xauusd-xagusd", timeframe="2h")],
                                TeamMemory(team_name="k"), llm, 14)) == 1


class TestElCasoLlevaLasMetricasDelAjuste:
    def _outcome(self, **extra):
        from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome
        from team_agent.schemas.strategy import StrategyIdea

        idea = StrategyIdea(
            name="Reversión en oro", source="self-generated", type="mean_reversion",
            rationale="r", entry_condition="e", exit_condition="s",
            instruments=["xauusd"], timeframe="1h", risk_profile="moderate",
            regime_fit=["sideways"], param_hints={})
        o = StrategyOutcome(idea=idea, strategy_id="MEAN_xauusd_1h_abc", n_trades_is=90)
        o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta: solo el 4% de la malla supera el piso"
        for k, v in extra.items():
            setattr(o, k, v)
        return o

    def test_el_caso_lleva_el_sharpe_al_doble_de_costes(self):
        from team_agent.agents.aprendiz import casos_desde

        c = casos_desde([self._outcome(
            sharpe_ajuste=1.1, ancho_meseta=0.04,
            sharpe_ajuste_costes_x2=-0.31, ratio_coste_expectancy=0.62)])[0]
        assert c.ancho_meseta == 0.04
        assert c.sharpe_ajuste_costes_x2 == -0.31
        assert c.ratio_coste_expectancy == 0.62

    def test_el_prompt_lo_muestra(self):
        from team_agent.agents.aprendiz import build_prompt, casos_desde

        casos = casos_desde([self._outcome(
            sharpe_ajuste=1.1, sharpe_ajuste_costes_x2=-0.31,
            ratio_coste_expectancy=0.62)])
        prompt = build_prompt(casos, [], 3)
        assert "-0.31" in prompt and "62%" in prompt


class TestElAprendizVeElMismoTerreno:
    """decisions/0056: el Aprendiz no ve ni un dato más que el Researcher, y
    tampoco uno menos. Si el Researcher ve el mapa, el Aprendiz también."""

    MAPA = "MAPA DEL TERRENO (recuentos, hasta la sesión 9; no son órdenes)"

    def test_el_prompt_lo_incluye_y_explica_para_que(self):
        from team_agent.agents.aprendiz import build_prompt

        p = build_prompt([caso()], [], 3, terreno=self.MAPA)
        assert "MAPA DEL TERRENO" in p
        assert "acotar el ámbito" in p

    def test_sin_terreno_el_prompt_es_el_de_siempre(self):
        from team_agent.agents.aprendiz import build_prompt

        assert build_prompt([caso()], [], 3, terreno=None) == build_prompt([caso()], [], 3)
        assert build_prompt([caso()], [], 3, terreno="") == build_prompt([caso()], [], 3)

    def test_run_aprendiz_lo_reenvia(self):
        from team_agent.agents.aprendiz import run_aprendiz

        llm = LLMFalso(respuesta([{"pattern": "la reversión en eurusd 4h no paga el spread",
                                   "symbol": "eurusd", "timeframe": "4h"}]))
        run_aprendiz([caso()], TeamMemory(team_name="kimi"), llm, 3, terreno=self.MAPA)
        assert "MAPA DEL TERRENO" in llm.prompts[0]


class TestH11ElPromptPorDefectoEsByteAByte:
    """Ruling H11: sha256 del prompt del Aprendiz en el commit base (dc2e097,
    antes de la Tarea 5), fijado para `vigentes=[]` y `n_reglas=3` con el
    `caso()` por defecto. Sin terreno (o con terreno vacío) tiene que seguir
    siendo este mismo prompt.

    Recalculado una vez en decisions/0163, que añade "(deflated …)" al caso
    para todos los modos; verificado que quitando ese texto da el sha de
    dc2e097."""

    SHA_BASE = "273f2e6fc907e1d42bd37d5d13e0f71f13c0dd7d313aa54131710d97b776601d"

    def test_sin_terreno(self):
        import hashlib
        p = build_prompt([caso()], [], 3)
        assert hashlib.sha256(p.encode("utf-8")).hexdigest() == self.SHA_BASE

    def test_terreno_none_explicito_tambien(self):
        import hashlib
        p = build_prompt([caso()], [], 3, terreno=None)
        assert hashlib.sha256(p.encode("utf-8")).hexdigest() == self.SHA_BASE


class TestLasCandidatasDelForenseSonContexto:
    CANDIDATA = {"pattern": "CANDIDATA: la reversión en eurusd 4h no paga el spread",
                 "scope": {"symbol": "eurusd", "timeframe": "4h"}}

    def test_el_prompt_las_muestra_como_hipotesis(self):
        from team_agent.agents.aprendiz import build_prompt

        p = build_prompt([caso()], [], 3, candidatas=[self.CANDIDATA])
        assert "HIPÓTESIS DE REGLA PROPUESTAS POR EL FORENSE" in p
        assert "no son reglas; contrastalas con los casos" in p
        assert "CANDIDATA: la reversión en eurusd 4h" in p and "eurusd 4h" in p

    def test_sin_candidatas_el_prompt_es_byte_a_byte_el_de_siempre(self):
        from team_agent.agents.aprendiz import build_prompt

        base = build_prompt([caso()], [], 3)
        assert build_prompt([caso()], [], 3, candidatas=None) == base
        assert build_prompt([caso()], [], 3, candidatas=[]) == base

    def test_lo_que_devuelve_el_modelo_pasa_los_filtros_de_siempre(self):
        """Aunque copie la candidata, una regla sin respaldo en los casos no
        entra (RESPALDO_MINIMO, decisions/0070)."""
        from team_agent.agents.aprendiz import run_aprendiz

        llm = LLMFalso(respuesta([{"pattern": "nada funciona en ndx 1h",
                                   "symbol": "ndx", "timeframe": "1h"}]))
        reglas = run_aprendiz([caso()], TeamMemory(team_name="kimi"), llm, 3,
                              candidatas=[{"pattern": "nada funciona en ndx 1h",
                                           "scope": {"symbol": "ndx", "timeframe": "1h"}}])
        assert "HIPÓTESIS DE REGLA" in llm.prompts[0]
        assert reglas == []
