"""Qué parte de un motivo de veto puede volver al generador de ideas.

Los gates se calculan sobre el tramo que no se usó para ajustar, así que sus
resultados llevan información de ese tramo. Enseñárselos al Researcher a través
de la memoria haría que, acumulado sobre decenas de sesiones, el generador
aprendiera qué funciona **ahí** — el sobreajuste que la partición existe para
impedir, a nivel de sistema (decisions/0049).
"""

from __future__ import annotations

import pytest

from team_agent.agents.motivos import OCULTO, motivo_para_el_equipo


class TestLoQueSePuedeVer:
    """Lo medido sobre el tramo de ajuste o sobre el código: sí."""

    @pytest.mark.parametrize("motivo", [
        "falta la función obligatoria 'indicators'",
        "error de sintaxis en la línea 1: invalid syntax",
        "la señal no dispara nunca: revisar si las condiciones se contradicen",
        "parámetros declarados que no cambian ninguna señal: atr_len",
        "el rango de down_bars está mal especificado: el óptimo mejora más allá",
        "entorno frágil: solo 2 de 8 vecinos superan el piso",
        "ninguno de los 25 ensayos alcanzó el mínimo de 10 operaciones: la idea "
        "no opera lo suficiente sobre este instrumento y timeframe",
        "usa datos futuros en ['atr']",
        "la respuesta se cortó al agotar el límite de 16000 tokens",
        "el Sharpe no sobrevive al sesgo de selección: DSR 0.04 tras 25 ensayos",
        "no se pudo calcular el Deflated Sharpe: sin ese dato no hay forma de "
        "descartar que el resultado venga del sesgo de selección",
        "sin meseta: solo el 4% de la malla supera el piso",
        "evidencia insuficiente en el tramo de ajuste: 41 operaciones, se exigen 50",
        "el stop declarado (2.90xATR) no se disparó en ninguna de las 60 "
        "operaciones: está fuera de alcance y la estrategia no tiene protección real",
        "no se pudo sondear ningún vecino",
        "Contrato incumplido:\n  - generate_signals acepta ['n'] pero PARAM_SPACE declara ['periodo']",
        "Código inválido:\n  - falta PARAM_SPACE",
        "el edge no sobrevive al doble de costes en el tramo de ajuste "
        "(Sharpe -0.31 con costes x2, y los costes se llevan el 140% del "
        "beneficio bruto por operación)",
    ])
    def test_pasa_entero(self, motivo):
        assert motivo_para_el_equipo(motivo) == motivo


class TestLoQueSeCorta:
    """Lo que solo se sabe evaluando: no."""

    @pytest.mark.parametrize("motivo", [
        "el edge no sobrevive al doble de costes (Sharpe -0.63)",
        "el Challenger la rechaza de plano: el monkey test (p=0.52) muestra...",
        "evidencia insuficiente: 11 IS / 13 OOS, se exigen 50 en cada tramo",
    ])
    def test_se_oculta(self, motivo):
        assert motivo_para_el_equipo(motivo) == OCULTO


class TestMotivosMezclados:
    def test_si_todo_es_visible_no_se_añade_el_generico(self):
        m = motivo_para_el_equipo(
            "la señal no dispara nunca; parámetros que no cambian ninguna señal: x")
        assert OCULTO not in m


class TestCasosLimite:
    @pytest.mark.parametrize("valor", [None, "", "   "])
    def test_sin_motivo(self, valor):
        assert motivo_para_el_equipo(valor) == OCULTO

    def test_un_motivo_desconocido_se_oculta(self):
        """Ante la duda, no se enseña: un motivo nuevo podría llevar cifras."""
        assert motivo_para_el_equipo("algo que nadie previó") == OCULTO

    def test_un_float_de_pandas_no_revienta(self):
        import numpy as np
        assert motivo_para_el_equipo(np.nan) == OCULTO


class TestLoQueVeElResearcher:
    def test_el_prompt_no_lleva_cifras_del_tramo_de_evaluacion(self):
        from datetime import date

        from team_agent.agents.researcher import build_prompt
        from team_agent.schemas.memory import TeamMemory, VetoRecord
        from team_agent.schemas.orchestrator import OrchestratorOutput

        memoria = TeamMemory(team_name="kimi")
        memoria.vetoed_strategies.append(VetoRecord(
            id="v1", strategy_name="RSI en oro", strategy_type="mean_reversion",
            idea_signature="f", scope={"symbol": "xauusd", "timeframe": "1h"},
            veto_reason="el edge no sobrevive al doble de costes (Sharpe -0.63); "
                        "el Sharpe no sobrevive al sesgo de selección: DSR 0.04",
            veto_date=date.today(), challenger_verdict="STRONG_REJECT",
            auto_veto_triggered=True, session_number=1))

        brief = OrchestratorOutput(
            mode="exploration", context_brief="x", focus_hint="y",
            target_asset_classes=[], avoid=[], session_number=2, n_ideas_target=5)
        prompt = build_prompt(brief, memoria, "2018-01-01", 5)

        assert "RSI en oro" in prompt, "el nombre sí se ve: evita repetirla"
        assert "-0.63" not in prompt, "la cifra del tramo de evaluación no cruza"
        assert "sesgo de selección" in prompt, (
            "el DSR se calcula sobre el tramo de ajuste desde decisions/0052")
        assert OCULTO in prompt, "el estrés de costes de evaluación sí se resume"


class TestLasMarcasNuevasNoAbrenLaPuertaAlTramoDeEvaluacion:
    """El riesgo real de ensanchar la lista blanca: que una marca nueva case
    con un texto viejo que sí lleva cifras de evaluación (decisions/0049)."""

    def test_la_mitad_de_evaluacion_sigue_oculta(self):
        assert motivo_para_el_equipo(
            "evidencia insuficiente en el tramo de evaluación: 13 operaciones, "
            "se exigen 50") == OCULTO

    def test_el_formato_viejo_de_evidencia_sigue_oculto(self):
        assert motivo_para_el_equipo(
            "evidencia insuficiente: 11 IS / 13 OOS, se exigen 50 en cada tramo"
        ) == OCULTO

    def test_el_estres_de_costes_de_evaluacion_sigue_oculto(self):
        m = motivo_para_el_equipo("el edge no sobrevive al doble de costes (Sharpe -0.63)")
        assert m == OCULTO
        assert "-0.63" not in m

    def test_se_conserva_lo_visible_y_se_resume_el_resto(self):
        m = motivo_para_el_equipo(
            "entorno frágil: solo 2 de 8 vecinos superan el piso; "
            "el edge no sobrevive al doble de costes (Sharpe -0.63)")
        assert "entorno frágil" in m
        assert OCULTO in m
        assert "-0.63" not in m


class TestPorEtapa:
    """Coder y Optimizer solo tocan el código y el tramo de ajuste: sus
    motivos pasan enteros sin depender de acertar con una marca."""

    def test_un_fallo_del_coder_pasa_entero(self):
        from team_agent.agents.motivos import ETAPAS_DEL_AJUSTE
        assert "coder" in ETAPAS_DEL_AJUSTE
        motivo = "algo que nadie previó al escribir el código"
        assert motivo_para_el_equipo(motivo, etapa="coder") == motivo

    def test_la_etapa_de_gates_no_da_pase_libre(self):
        assert motivo_para_el_equipo(
            "el Challenger la rechaza de plano: el monkey test (p=0.52) muestra...",
            etapa="gates") == OCULTO

    def test_sin_motivo_la_etapa_no_inventa_nada(self):
        assert motivo_para_el_equipo(None, etapa="coder") == OCULTO

    def test_las_etapas_son_las_constantes_de_session(self):
        from team_agent.agents.motivos import ETAPAS_DEL_AJUSTE
        from team_agent.graph.session import DROPPED_AT_CODER, DROPPED_AT_OPTIMIZER
        assert ETAPAS_DEL_AJUSTE == (DROPPED_AT_CODER, DROPPED_AT_OPTIMIZER)


class TestLasMarcasNuevasNoCasanConTextoLibreDeEvaluacion:
    """H2: una marca nueva se compara con startswith, no con `in`, para que un
    texto libre del Challenger que mencione el motivo de pasada siga oculto."""

    def test_mencion_libre_del_sesgo_de_seleccion_sigue_oculta(self):
        assert motivo_para_el_equipo(
            "el Challenger la rechaza de plano: el sesgo de selección explica "
            "el Sharpe 1.9 de evaluación") == OCULTO

    def test_el_prefijo_completo_en_medio_del_fragmento_sigue_oculto(self):
        """No basta con que el prefijo aparezca: tiene que estar al principio
        del fragmento. Si no, un texto libre que lo cite igual se oculta."""
        assert motivo_para_el_equipo(
            "según el Challenger el sharpe no sobrevive al sesgo de selección "
            "(Sharpe 1.9)") == OCULTO

    def test_cada_marca_de_gate_nuevo_esta_en_la_tupla_de_prefijos(self):
        """Ata las 9 marcas de decisions/0142 a `_POR_PREFIJO`: si una se
        agregara por error a `_POR_SUBCADENA` (o a ninguna), este test lo
        marca, en vez de dejar que vuelva a abrirse el agujero de H2."""
        from team_agent.agents.motivos import _POR_PREFIJO, _POR_SUBCADENA

        marcas_de_0142 = (
            "el sharpe no sobrevive al sesgo de selección",
            "no se pudo calcular el deflated sharpe",
            "sin meseta",
            "evidencia insuficiente en el tramo de ajuste",
            "el stop declarado",
            "el edge no sobrevive al doble de costes en el tramo de ajuste",
            "no se pudo sondear",
            "contrato incumplido",
            "código inválido",
        )
        for marca in marcas_de_0142:
            assert marca in _POR_PREFIJO, marca
            assert marca not in _POR_SUBCADENA, marca


class TestElTextoDeLosJuecesSeOcultaPorOrigen:
    """I1 (revisión final): el texto libre de un juez no se filtra por marcas.

    El fragmento del auto-veto del Challenger se añade SIEMPRE el último, tras
    los motivos puros de los gates (risk_manager.auto_veto_challenger), y su
    `key_argument` es texto libre que puede contener cualquier marca vieja
    —que se comparan con `in`— y cifras del tramo de evaluación. Puede llevar
    además ";", con lo que lo que sigue se juzgaría como fragmento suelto.
    """

    @pytest.mark.parametrize("argumento", [
        "con Sharpe OOS 0.12 la estrategia no opera lo suficiente",
        "usa datos futuros: el Sharpe OOS de 2.4 es imposible",
        "ninguna variante resultó rentable fuera de muestra (Sharpe -0.8)",
        "entorno frágil: el OOS cae 60%",
    ])
    def test_el_argumento_del_challenger_no_cruza_aunque_lleve_marcas(self, argumento):
        m = motivo_para_el_equipo(f"el Challenger la rechaza de plano: {argumento}")
        assert m == OCULTO

    def test_un_punto_y_coma_dentro_del_argumento_no_abre_la_puerta(self):
        m = motivo_para_el_equipo(
            "el Challenger la rechaza de plano: no hay edge; "
            "sin meseta real, el OOS cae 60%")
        assert m == OCULTO
        assert "60%" not in m

    def test_el_motivo_puro_anterior_al_challenger_se_sigue_viendo(self):
        m = motivo_para_el_equipo(
            "evidencia insuficiente en el tramo de ajuste: 11 operaciones, se "
            "exigen 50; el Challenger la rechaza de plano: no opera lo "
            "suficiente, Sharpe OOS 0.12")
        assert m == ("evidencia insuficiente en el tramo de ajuste: 11 "
                     "operaciones, se exigen 50; descartada en la evaluación")

    def test_el_prefijo_del_challenger_no_distingue_mayusculas(self):
        assert motivo_para_el_equipo(
            "  EL CHALLENGER LA RECHAZA DE PLANO: datos futuros") == OCULTO


class TestTextoLibreDelRiskManager:
    """Con el Risk Manager consultado, el motivo lo escribió el modelo viendo
    el tramo de evaluación: se oculta entero, sin mirar marcas."""

    LIBRE = "ninguna configuración resultó rentable con Sharpe OOS 0.31"

    def test_el_parametro_lo_oculta_entero(self):
        assert motivo_para_el_equipo(self.LIBRE, texto_libre=True) == OCULTO

    def test_sin_el_parametro_se_mantiene_el_comportamiento(self):
        assert motivo_para_el_equipo(self.LIBRE) == self.LIBRE

    def _outcome(self):
        from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome
        from team_agent.schemas.strategy import StrategyIdea

        idea = StrategyIdea(
            name="X", source="s", type="mean_reversion", rationale="r",
            entry_condition="e", exit_condition="s", instruments=["eurusd"],
            timeframe="4h", risk_profile="moderate", regime_fit=["sideways"],
            param_hints={})
        o = StrategyOutcome(idea=idea, strategy_id="MEAN_eurusd_4h_abcd1234",
                            n_trades_is=90)
        o.dropped_at, o.reason = DROPPED_AT_GATES, self.LIBRE
        o.risk_manager_consulted = True
        return o

    def test_mejorador(self):
        from team_agent.agents.mejorador import diagnosticos_desde
        assert diagnosticos_desde([self._outcome()])[0].motivo == OCULTO

    def test_aprendiz(self):
        from team_agent.agents.aprendiz import casos_desde
        assert casos_desde([self._outcome()])[0].motivo == OCULTO

    def test_researcher(self):
        from datetime import date

        from team_agent.agents.researcher import build_prompt
        from team_agent.schemas.memory import TeamMemory, VetoRecord
        from team_agent.schemas.orchestrator import OrchestratorOutput

        memoria = TeamMemory(team_name="kimi")
        memoria.vetoed_strategies.append(VetoRecord(
            id="v1", strategy_name="RSI en oro", strategy_type="mean_reversion",
            scope={"symbol": "xauusd", "timeframe": "1h"},
            veto_reason=self.LIBRE, veto_date=date.today(),
            auto_veto_triggered=False, session_number=1))
        brief = OrchestratorOutput(
            mode="exploration", context_brief="x", focus_hint="y",
            target_asset_classes=[], avoid=[], session_number=2, n_ideas_target=5)
        prompt = build_prompt(brief, memoria, "2018-01-01", 5)
        assert "RSI en oro" in prompt
        assert "0.31" not in prompt and "resultó rentable" not in prompt
