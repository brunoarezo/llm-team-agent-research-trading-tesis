"""El rol que mejora ideas caídas.

Lo que se fija aquí es lo único que puede invalidarlo: que no vea el tramo con
el que se juzga. Si lo viera, la mejora quedaría ajustada a ese tramo y la
versión nueva no se podría evaluar honestamente (decisions/0050).
"""

from __future__ import annotations

import pytest

from team_agent.agents.mejorador import Diagnostico, build_prompt, diagnosticos_desde
from team_agent.schemas.strategy import StrategyIdea


def idea(nombre="Ruptura de canal en oro"):
    return StrategyIdea(
        name=nombre, source="self-generated", type="breakout",
        rationale="las rupturas de rango persisten",
        entry_condition="cierre sobre el canal alto",
        exit_condition="cierre bajo el canal bajo", instruments=["xauusd"],
        timeframe="4h", risk_profile="moderate", regime_fit=["bull"],
        param_hints={})


def diag(**kw):
    base = dict(idea=idea(), codigo="def generate_signals(df, n):\n    ...",
                motivo="descartada en la evaluación", sharpe_ajuste=1.82,
                operaciones_ajuste=140, ancho_meseta=0.18, parametros={"canal": 31})
    return Diagnostico(**{**base, **kw})


class TestNoVeElTramoDeEvaluacion:
    """La condición sin la cual todo esto es inválido."""

    def test_no_lleva_cifras_del_tramo_de_evaluacion(self):
        p = build_prompt([diag(motivo="descartada en la evaluación")], 3)
        # El motivo llega saneado, sin el número que la mató.
        assert "descartada en la evaluación" in p
        for cifra in ("-0.63", "DSR 0.04", "p=0.52"):
            assert cifra not in p

    def test_un_motivo_con_cifras_no_deberia_llegar_asi(self):
        """El saneado ocurre antes; aquí se comprueba que si llegara sucio se
        vería, para que el fallo no pase inadvertido."""
        from team_agent.agents.motivos import motivo_para_el_equipo

        sucio = "el edge no sobrevive al doble de costes (Sharpe -0.63)"
        assert "-0.63" not in motivo_para_el_equipo(sucio)

    def test_si_muestra_el_tramo_de_ajuste_y_lo_dice(self):
        """Lo que sí puede ver, etiquetado para que no lo confunda."""
        p = build_prompt([diag()], 3)
        assert "EN EL TRAMO CON EL QUE SE AJUSTÓ" in p
        assert "1.82" in p and "140" in p and "18%" in p

    def test_un_fallo_del_coder_llega_entero(self):
        from team_agent.agents.mejorador import diagnosticos_desde
        from team_agent.graph.session import DROPPED_AT_CODER, StrategyOutcome

        o = StrategyOutcome(idea=idea(), strategy_id="BREA_xauusd_4h_a")
        o.dropped_at = DROPPED_AT_CODER
        o.reason = "Código inválido:\n  - falta PARAM_SPACE"
        assert diagnosticos_desde([o])[0].motivo == o.reason

    def test_un_motivo_sin_marca_tambien_llega_entero_por_la_etapa(self):
        """Este motivo no calza con ninguna marca de `motivos.py`: si
        `diagnosticos_desde` dejara de pasar `etapa=`, caería a OCULTO."""
        from team_agent.agents.mejorador import diagnosticos_desde
        from team_agent.graph.session import DROPPED_AT_CODER, StrategyOutcome

        o = StrategyOutcome(idea=idea(), strategy_id="BREA_xauusd_4h_b")
        o.dropped_at = DROPPED_AT_CODER
        o.reason = "algo que nadie previó en el coder"
        assert diagnosticos_desde([o])[0].motivo == o.reason

    def test_explica_por_que_no_ve_el_resto(self):
        """Sin la explicación, el modelo podría pedirlo o suponerlo."""
        p = build_prompt([diag()], 3)
        assert "no verás cómo se comportaron donde se las juzga" in p.lower()

    def test_ninguna_metrica_nueva_es_del_tramo_de_evaluacion(self):
        """Centinelas: las cinco métricas salen de `bt_is` y del optimizador.
        Se inyecta `n_trades_oos=7777` en el outcome -un dato que solo existe
        en el tramo de evaluación- y se comprueba que `diagnosticos_desde` no
        lo deja pasar al prompt."""
        from team_agent.agents.mejorador import diagnosticos_desde
        from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome

        o = StrategyOutcome(idea=idea(), strategy_id="BREA_xauusd_4h_c",
                             n_trades_is=90, n_trades_oos=7777)
        o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta"
        o.sharpe_ajuste_costes_x2, o.ratio_coste_expectancy = 0.4, 0.2

        prompt = build_prompt(diagnosticos_desde([o]), 2)
        for centinela in ("7777", "0.0431", "0.5231", "outsample", "fuera de muestra"):
            assert centinela not in prompt


class TestLoQueLePide:
    def test_da_criterios_de_diagnostico(self):
        p = build_prompt([diag()], 3)
        assert "meseta estrecha" in p
        assert "Sharpe bajo en ajuste" in p

    def test_exige_razon_economica_para_cada_filtro(self):
        """Un filtro sin razón es un parámetro más con el que sobreajustar."""
        p = build_prompt([diag()], 3)
        assert "¿por qué el mercado paga esto?" in p

    def test_prohibe_retocar_parametros(self):
        """De eso ya se encarga el optimizador."""
        p = build_prompt([diag()], 3)
        assert "Retocar los valores de los parámetros" in p

    def test_dice_que_la_version_nueva_se_evalua_entera(self):
        """Refinar heredando el presupuesto sería minería de datos."""
        p = build_prompt([diag()], 3)
        assert "entera y desde cero" in p
        assert "no hereda nada" in p

    def test_lleva_el_universo_disponible(self):
        """Puede cambiar de instrumento, así que necesita saber cuáles hay."""
        p = build_prompt([diag()], 3)
        assert "INSTRUMENTOS DISPONIBLES" in p


class TestVariosCasos:
    def test_numera_los_casos(self):
        p = build_prompt([diag(), diag(idea=idea("Otra"))], 3)
        assert "--- CASO 1 ---" in p and "--- CASO 2 ---" in p

    def test_aguanta_una_idea_sin_codigo(self):
        p = build_prompt([diag(codigo=None)], 3)
        assert "(no se conservó)" in p

    def test_aguanta_datos_ausentes(self):
        p = build_prompt([diag(sharpe_ajuste=None, ancho_meseta=None)], 3)
        assert "no disponible" in p


class TestSeleccionDeCasos:
    def test_se_saltan_las_aprobadas(self):
        from team_agent.graph.session import StrategyOutcome

        o1 = StrategyOutcome(idea=idea("A"), strategy_id="S1"); o1.approved = True
        o2 = StrategyOutcome(idea=idea("B"), strategy_id="S2")
        o2.dropped_at, o2.reason = "gates", "la señal no dispara nunca"

        ds = diagnosticos_desde([o1, o2])
        assert [d.idea.name for d in ds] == ["B"]

    def test_se_saltan_los_errores_no_controlados(self):
        """De un 429 no hay nada que aprender (decisions/0047)."""
        from team_agent.graph.session import DROPPED_AT_ERROR, StrategyOutcome

        o = StrategyOutcome(idea=idea("C"), strategy_id="ERROR_1")
        o.dropped_at, o.reason = DROPPED_AT_ERROR, "RuntimeError: 429"
        assert diagnosticos_desde([o]) == []

    def test_el_motivo_llega_saneado(self):
        from team_agent.graph.session import StrategyOutcome

        o = StrategyOutcome(idea=idea("D"), strategy_id="S1")
        o.dropped_at = "gates"
        o.reason = "el edge no sobrevive al doble de costes (Sharpe -0.63)"
        d = diagnosticos_desde([o])[0]
        assert "-0.63" not in d.motivo


class TestSeleccionDeLasMasPrometedoras:
    """No se le vuelcan todas las caídas: cada caso lleva su código completo.

    Con veinte, el prompt se vuelve enorme, caro y sin foco (decisions/0050).
    """

    def _caida(self, nombre, etapa, ops=0):
        from team_agent.graph.session import StrategyOutcome

        o = StrategyOutcome(idea=idea(nombre), strategy_id=f"S_{nombre}")
        o.dropped_at, o.reason = etapa, "motivo"
        o.n_trades_is = ops
        return o

    def test_respeta_el_tope(self):
        from team_agent.graph.session import DROPPED_AT_GATES

        caidas = [self._caida(f"i{i}", DROPPED_AT_GATES, ops=i) for i in range(20)]
        assert len(diagnosticos_desde(caidas)) == 6

    def test_prioriza_las_que_llegaron_mas_lejos(self):
        """Una que superó el optimizador tiene tesis, operaciones y meseta: un
        filtro puede arreglarla. Una que ni compiló no ofrece nada."""
        from team_agent.graph.session import (
            DROPPED_AT_CODER, DROPPED_AT_GATES, DROPPED_AT_OPTIMIZER)

        caidas = [
            self._caida("del coder", DROPPED_AT_CODER),
            self._caida("de los gates", DROPPED_AT_GATES, ops=100),
            self._caida("del optimizer", DROPPED_AT_OPTIMIZER, ops=80),
        ]
        nombres = [d.idea.name for d in diagnosticos_desde(caidas)]
        assert nombres == ["de los gates", "del optimizer", "del coder"]

    def test_dentro_del_mismo_nivel_manda_el_numero_de_operaciones(self):
        """Una idea que dispara mucho tiene margen para un filtro; una que
        apenas opera no se arregla filtrando todavía más."""
        from team_agent.graph.session import DROPPED_AT_GATES

        caidas = [self._caida("pocas", DROPPED_AT_GATES, ops=12),
                  self._caida("muchas", DROPPED_AT_GATES, ops=400)]
        assert [d.idea.name for d in diagnosticos_desde(caidas)] == ["muchas", "pocas"]

    def test_el_tope_es_configurable(self):
        from team_agent.graph.session import DROPPED_AT_GATES

        caidas = [self._caida(f"i{i}", DROPPED_AT_GATES) for i in range(10)]
        assert len(diagnosticos_desde(caidas, max_casos=2)) == 2


class TestLasMetricasVienenDelOutcome:
    """Hasta decisions/0144 se pedían con `getattr` a una dataclass que no las
    tenía, así que el prompt decía siempre "no disponible"."""

    def _outcome(self, **extra):
        from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome
        from team_agent.schemas.strategy import StrategyIdea

        idea = StrategyIdea(
            name="x", source="self-generated", type="mean_reversion", rationale="r",
            entry_condition="e", exit_condition="s", instruments=["xauusd"],
            timeframe="1h", risk_profile="moderate", regime_fit=["sideways"],
            param_hints={})
        o = StrategyOutcome(idea=idea, strategy_id="MEAN_xauusd_1h_abc", n_trades_is=90)
        o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta: solo el 4% de la malla supera el piso"
        for k, v in extra.items():
            setattr(o, k, v)
        return o

    def test_lee_las_metricas_del_outcome_y_no_de_getattr(self):
        from team_agent.agents.mejorador import diagnosticos_desde

        d = diagnosticos_desde([self._outcome(
            sharpe_ajuste=1.8, ancho_meseta=0.04, parametros={"periodo": 12},
            sharpe_ajuste_costes_x2=-0.31, ratio_coste_expectancy=0.62)])[0]

        assert d.sharpe_ajuste == 1.8
        assert d.ancho_meseta == 0.04
        assert d.parametros == {"periodo": 12}
        assert d.sharpe_ajuste_costes_x2 == -0.31
        assert d.ratio_coste_expectancy == 0.62

    def test_el_prompt_muestra_el_sharpe_al_doble_y_el_porcentaje(self):
        from team_agent.agents.mejorador import build_prompt, diagnosticos_desde

        d = diagnosticos_desde([self._outcome(
            sharpe_ajuste=1.8, sharpe_ajuste_costes_x2=-0.31,
            ratio_coste_expectancy=0.62)])
        prompt = build_prompt(d, 3)
        assert "-0.31" in prompt
        assert "62%" in prompt

    def test_explica_el_edge_mas_fino_que_el_spread(self):
        from team_agent.agents.mejorador import build_prompt

        prompt = build_prompt([], 3)
        assert "más fino que el spread" in prompt
        assert "timeframe más largo" in prompt

    def test_sin_metricas_el_prompt_no_dice_nan(self):
        import re

        from team_agent.agents.mejorador import build_prompt, diagnosticos_desde

        prompt = build_prompt(diagnosticos_desde([self._outcome()]), 1)
        assert not re.search(r"\bnan\b", prompt, re.IGNORECASE)
        assert "no disponible" in prompt


class TestElMejoradorVeLaMemoria:
    """decisions/0150: aprueba el 1,9 % contra el 4,7 % del Researcher, y la
    diferencia más visible entre los dos es que uno ve la memoria y el otro no."""

    def _reglas(self):
        from team_agent.schemas.memory import DesignRule

        return [
            DesignRule(kind="sterile", pattern="REGLA-DEL-ORO-4H",
                       scope={"symbol": "xauusd", "timeframe": "4h"}, session_added=1),
            DesignRule(kind="sterile", pattern="REGLA-REFUTADA", scope={"timeframe": "4h"},
                       n_contradict=2, session_added=1),
            DesignRule(kind="sterile", pattern="REGLA-AJENA",
                       scope={"symbol": "ndx", "timeframe": "1h"}, session_added=1),
        ]

    def test_solo_entran_las_reglas_que_alcanzan_a_algun_caso(self):
        p = build_prompt([diag(symbol="xauusd", timeframe="4h")], 3, reglas=self._reglas())
        assert "LO QUE EL EQUIPO YA SABE DE ESTOS ÁMBITOS" in p
        assert "REGLA-DEL-ORO-4H" in p
        assert "[REFUTADA POR LA PROPIA BASE APROBADA] REGLA-REFUTADA" in p
        assert "REGLA-AJENA" not in p

    def test_el_bloque_va_antes_de_como_diagnosticar(self):
        p = build_prompt([diag(symbol="xauusd", timeframe="4h")], 3,
                         reglas=self._reglas(), terreno="MAPA DEL TERRENO (x)")
        assert (p.index("LO QUE EL EQUIPO YA SABE") < p.index("MAPA DEL TERRENO")
                < p.index("CÓMO DIAGNOSTICAR"))

    def test_sin_memoria_el_prompt_es_byte_a_byte_el_de_siempre(self):
        d = [diag(symbol="xauusd", timeframe="4h")]
        assert build_prompt(d, 3) == build_prompt(d, 3, reglas=None, terreno=None)
        assert build_prompt(d, 3) == build_prompt(d, 3, reglas=[], terreno="")

    def test_sin_reglas_que_alcancen_ni_terreno_no_hay_bloque(self):
        p = build_prompt([diag(symbol="eurusd", timeframe="1h")], 3,
                         reglas=[self._reglas()[0]])
        assert "LO QUE EL EQUIPO YA SABE" not in p

    def test_una_regla_que_alcanza_a_dos_casos_sale_una_vez(self):
        p = build_prompt([diag(symbol="xauusd", timeframe="4h"),
                          diag(symbol="ndx", timeframe="4h")], 3, reglas=self._reglas())
        assert p.count("REGLA-REFUTADA") == 1

    def test_diagnosticos_desde_rellena_el_ambito_desde_el_id(self):
        from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome

        o = StrategyOutcome(idea=idea(), strategy_id="BREA_xauusd_4h_abc", n_trades_is=90)
        o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta"
        d = diagnosticos_desde([o])[0]
        assert (d.symbol, d.timeframe) == ("xauusd", "4h")

    def test_ninguna_cifra_del_tramo_de_evaluacion(self):
        from team_agent.agents.terreno import Celda, MapaTerreno, describir_terreno

        terreno = describir_terreno(MapaTerreno("kimi", 9, (
            Celda("ruptura", "4h", "xauusd", 12, 2, 1, 5, 4),)))
        p = build_prompt([diag(symbol="xauusd", timeframe="4h")], 3,
                         reglas=self._reglas(), terreno=terreno).lower()
        for centinela in ("7777", "0.0431", "outsample", "fuera de muestra"):
            assert centinela not in p

    def test_ningun_outcome_real_del_tramo_de_evaluacion_se_filtra(self):
        """H3: inyección real, no un diagnóstico armado a mano.

        Un `StrategyOutcome` tal cual lo arma la sesión, con `n_trades_oos` y
        las demás cifras del tramo con el que se juzga, pasado por
        `diagnosticos_desde` y luego por `build_prompt` en v2 con reglas y
        terreno: ninguna de esas cifras debería poder aparecer, porque
        `Diagnostico` no las guarda."""
        from team_agent.agents.terreno import Celda, MapaTerreno, describir_terreno
        from team_agent.graph.session import DROPPED_AT_GATES, StrategyOutcome

        o = StrategyOutcome(idea=idea(), strategy_id="BREA_xauusd_4h_abc",
                            n_trades_is=90, n_trades_oos=7777)
        o.dropped_at, o.reason = DROPPED_AT_GATES, "sin meseta"
        o.sharpe_ajuste, o.ancho_meseta = 1.1, 0.15
        terreno = describir_terreno(MapaTerreno("kimi", 9, (
            Celda("ruptura", "4h", "xauusd", 12, 2, 1, 5, 4),)))
        p = build_prompt(diagnosticos_desde([o]), 3, reglas=self._reglas(), terreno=terreno)
        assert "7777" not in p

    def test_build_prompt_sin_memoria_tiene_el_sha_de_siempre(self):
        """H11: sha256 fijado en el commit base aea775e, antes de esta tarea.

        Congela el contrato de la Parte A (reglas=None, terreno=None -> el
        prompt `completa` de hoy, byte a byte).

        Recalculado una vez en decisions/0163 (línea del Deflated Sharpe para
        todos los modos); sin esa línea da el sha de aea775e."""
        import hashlib

        d = [diag(), diag()]
        p = build_prompt(d, 3)
        assert hashlib.sha256(p.encode()).hexdigest() == (
            "371a513b5e610eb2f832a582b2adb8287bc47dd5b8c62d92df8cbca9157a360b")
