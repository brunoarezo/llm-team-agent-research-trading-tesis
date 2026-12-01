"""Tests del Evaluator, el Challenger y el Risk Manager.

Se prueban con modelos de mentira. Lo que hay que verificar no es qué opina un
LLM sino las propiedades estructurales del diseño: que el Challenger no vea la
narrativa del Evaluator, que los gates deterministas decidan antes que el
modelo, y que ninguna ausencia de dictamen se lea como aprobación.
"""

import math

import pytest

from team_agent.agents.challenger import build_prompt as challenger_prompt
from team_agent.agents.challenger import run_challenger
from team_agent.agents.evaluator import memory_percentile, run_evaluator
from team_agent.agents.risk_manager import (
    build_prompt as risk_prompt,
)
from team_agent.agents.risk_manager import (
    build_scope,
    deterministic_veto,
    run_risk_manager,
)
from team_agent.backtesting.engine import BacktestResult
from team_agent.schemas.evaluation import ChallengerOutput, ValidationReport
from team_agent.schemas.memory import ApprovedStrategy, TeamMemory
from team_agent.schemas.strategy import OptimizerOutput, StrategyIdea

SYM, TF = "xauusd", "1h"


class LLMFalso:
    def __init__(self, *respuestas: str):
        self.respuestas = list(respuestas)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuestas[min(len(self.prompts) - 1, len(self.respuestas) - 1)]


CHALLENGER_JSON = """{"overfitting_risk":"HIGH","regime_dependency_risk":"MEDIUM",
"cost_fragility_risk":"LOW","concentration_risk":"HIGH","decay_risk":"HIGH",
"lookahead_risk":"LOW","overall_verdict":"WEAK_REJECT","key_argument":"el edge es marginal"}"""

RISK_APPROVE = """{"decision":"APPROVE","reason":"resiste el estrés de costes",
"veto_scope":null,"position_size_hint":0.9}"""


@pytest.fixture
def idea():
    return StrategyIdea(
        name="Reversión RSI", source="self-generated", type="mean_reversion",
        rationale="rebote tras sobreventa", entry_condition="RSI bajo umbral",
        exit_condition="RSI sobre 50", instruments=["xauusd"], timeframe=TF,
        risk_profile="moderate", regime_fit=["sideways"], param_hints={},
    )


@pytest.fixture
def optimizer_output(idea):
    return OptimizerOutput(
        strategy_idea=idea, code="...", best_params={"periodo": 14},
        insample_sharpe=0.9, outsample_sharpe=0.6, n_trials_run=25, overfitting_flag=False,
    )


@pytest.fixture
def informe_limpio():
    return ValidationReport(
        lookahead_columns=[], sharpe_at_1x_costs=1.5, sharpe_at_1_5x_costs=1.2,
        sharpe_at_2x_costs=0.9, plateau_width=0.45, plateau_neighbor_min=1.1,
        wf_profitable_windows=5, wf_total_windows=6, wf_equity_r2=0.88,
        wf_slope_per_trade=0.4, monkey_p_value=0.01, monkey_n_samples=200,
        deflated_sharpe=0.99, n_optimizer_trials=25, expected_max_sharpe_by_chance=0.05,
        pnl_share_by_asset={SYM: 1.0}, pnl_share_by_direction={"Long": 1.0},
        config_sha="0" * 64,
    )


@pytest.fixture
def backtest():
    return BacktestResult(
        portfolio=None, n_trades=250, sharpe_ratio=0.6, sortino_ratio=0.8,
        calmar_ratio=0.5, max_drawdown=-0.12, total_return=0.35,
        win_rate=0.55, profit_factor=1.4, expectancy=0.002,
    )


@pytest.fixture
def evaluator_output(optimizer_output, backtest, informe_limpio):
    return run_evaluator(
        optimizer_output, backtest, informe_limpio, TeamMemory(team_name="kimi"),
        LLMFalso("Resultado sólido y consistente."),
    )


class TestIndependenciaDelChallenger:
    """decisions/0009: si leyera la narrativa del Evaluator, el debate dejaría
    de ser adversarial para ser un comentario sobre la opinión ajena."""

    def test_su_prompt_no_contiene_la_narrativa_del_evaluator(
        self, optimizer_output, informe_limpio, evaluator_output
    ):
        prompt = challenger_prompt(optimizer_output, informe_limpio)
        assert evaluator_output.narrative not in prompt

    def test_recibe_evidencia_para_sus_seis_preguntas(self, optimizer_output, informe_limpio):
        prompt = challenger_prompt(optimizer_output, informe_limpio)
        for concepto in ("meseta", "ventanas rentables", "costes 2x",
                         "reparto del PnL", "datos futuros", "monkey"):
            assert concepto.lower() in prompt.lower()

    def test_se_le_pide_explicitamente_buscar_fallos(self, optimizer_output, informe_limpio):
        assert "RAZONES PARA RECHAZAR" in challenger_prompt(optimizer_output, informe_limpio)


class TestFormatoEstructurado:
    def test_parsea_un_dictamen_valido(self, optimizer_output, informe_limpio):
        r = run_challenger(optimizer_output, informe_limpio, LLMFalso(CHALLENGER_JSON))
        assert r.ok
        assert r.value.overall_verdict == "WEAK_REJECT"
        assert r.format_failures == 0

    def test_reintenta_ante_un_valor_fuera_del_enum(self, optimizer_output, informe_limpio):
        """Con `str` plano "muy alto" habría pasado; con Literal dispara reintento."""
        malo = CHALLENGER_JSON.replace('"HIGH"', '"muy alto"', 1)
        r = run_challenger(optimizer_output, informe_limpio, LLMFalso(malo, CHALLENGER_JSON))
        assert r.ok
        assert r.format_failures == 1

    def test_se_rinde_si_el_modelo_nunca_cumple(self, optimizer_output, informe_limpio):
        r = run_challenger(optimizer_output, informe_limpio, LLMFalso("no pienso responder JSON"))
        assert not r.ok
        assert r.problems


class TestPercentilDeMemoria:
    def test_es_none_con_la_memoria_vacia(self):
        """Cero significaría "peor que todas", que es otra afirmación."""
        assert memory_percentile(1.0, TeamMemory(team_name="kimi")) is None

    def test_se_calcula_con_estrategias_previas(self):
        from datetime import date

        def aprobada(sharpe):
            return ApprovedStrategy(
                id=f"s{sharpe}", name="x", source="y", type="momentum", idea_signature=f"sig{sharpe}", symbol=SYM,
                timeframe=TF, code="", best_params={}, insample_sharpe=sharpe,
                outsample_sharpe=sharpe, sharpe_ratio=sharpe, sortino_ratio=1.0,
                max_drawdown=-0.1, n_trades_is=200, n_trades_oos=150,
                approved_date=date(2026, 1, 1), status="ACTIVE",
            )

        memoria = TeamMemory(team_name="kimi", active_strategies=[aprobada(0.2), aprobada(0.4)])
        assert memory_percentile(0.5, memoria) == pytest.approx(1.0)
        assert memory_percentile(0.3, memoria) == pytest.approx(0.5)

    def test_no_llega_al_prompt_del_evaluator(
            self, optimizer_output, backtest, informe_limpio):
        """Es una variable medida, no un criterio de aprobación.

        Entraba en la narrativa hasta decisions/0054 y creaba un trinquete: la
        base de comparación son las ya aprobadas, o sea lo mejor que el equipo
        encontró, así que el listón subía solo. Con una única aprobada de
        Sharpe 1,67, una candidata de 1,66 leía "supera al 0%".
        """
        from team_agent.agents.evaluator import build_prompt as evaluator_prompt

        for pct in (None, 0.0, 1.0):
            texto = evaluator_prompt(
                optimizer_output, backtest, informe_limpio, pct)
            assert "ya aprobadas" not in texto
            assert "estrategias previas" not in texto
            assert "supera al" not in texto


class TestGatesAntesQueElModelo:
    """decisions/0006: los gates deterministas no son opinables."""

    def test_veta_sin_consultar_al_llm(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        llm = LLMFalso(RISK_APPROVE)
        r = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio, llm,
            SYM, TF, n_trades_is=10, n_trades_oos=10,  # por debajo del piso
        )
        assert r.decision == "VETO"
        assert llm.prompts == [], "no debió consultarse al modelo"

    def test_un_rechazo_de_plano_del_challenger_veta_solo(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        ch = ChallengerOutput(
            overfitting_risk="HIGH", regime_dependency_risk="HIGH", cost_fragility_risk="HIGH",
            concentration_risk="HIGH", decay_risk="HIGH", lookahead_risk="HIGH",
            overall_verdict="STRONG_REJECT", key_argument="usa datos futuros",
        )
        motivos = deterministic_veto(informe_limpio, ch, TF, 500, 500)
        assert any("rechaza de plano" in m for m in motivos)

    def test_consulta_al_modelo_cuando_los_gates_pasan(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        llm = LLMFalso(RISK_APPROVE)
        r = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio, llm, SYM, TF, 500, 500
        )
        assert r.decision == "APPROVE"
        assert len(llm.prompts) == 1


class TestVetoAcotado:
    def test_el_scope_nombra_la_combinacion_concreta(self, optimizer_output):
        scope = build_scope(optimizer_output, SYM, TF)
        assert scope == {"strategy_type": "mean_reversion", "symbol": SYM, "timeframe": TF}

    def test_el_veto_lleva_scope_y_la_aprobacion_no(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        vetada = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio,
            LLMFalso(RISK_APPROVE), SYM, TF, 10, 10,
        )
        aprobada = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio,
            LLMFalso(RISK_APPROVE), SYM, TF, 500, 500,
        )
        assert vetada.veto_scope is not None
        assert aprobada.veto_scope is None

    def test_el_prompt_prohibe_prohibiciones_generales(
        self, evaluator_output, informe_limpio
    ):
        prompt = risk_prompt(evaluator_output, None, informe_limpio)
        assert "prohibiciones generales" in prompt


class TestAusenciaDeDictamen:
    """Ni el silencio del Challenger ni el del propio Risk Manager aprueban."""

    def test_se_le_dice_al_modelo_que_falta_el_adversarial(
        self, evaluator_output, informe_limpio
    ):
        prompt = risk_prompt(evaluator_output, None, informe_limpio)
        assert "NO consiguió emitir dictamen" in prompt
        assert "no como ausencia de objeciones" in prompt

    def test_si_el_risk_manager_no_responde_bien_veta(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        r = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio,
            LLMFalso("no respondo JSON"), SYM, TF, 500, 500,
        )
        assert r.decision == "VETO"
        assert "formato" in r.reason


class TestSugerenciaDePeso:
    def test_se_acota_al_maximo_de_concentracion(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        """El modelo pidió 0.9; el HRP nunca aceptaría esa concentración."""
        from team_agent.config.settings import HRP_MAX_WEIGHT

        r = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio,
            LLMFalso(RISK_APPROVE), SYM, TF, 500, 500,
        )
        assert r.position_size_hint == pytest.approx(HRP_MAX_WEIGHT)

    def test_un_veto_no_sugiere_peso(
        self, optimizer_output, evaluator_output, informe_limpio
    ):
        r = run_risk_manager(
            optimizer_output, evaluator_output, None, informe_limpio,
            LLMFalso(RISK_APPROVE), SYM, TF, 10, 10,
        )
        assert r.position_size_hint is None


class TestInstrumentoYConcentracion:
    """El Challenger ve QUÉ instrumento se midió, pero no como "concentración".

    Son dos cosas que estaban mezcladas en el mismo dato (decisions/0036):

    - La concentración **por activo** no es un criterio aquí. Sin portfolio,
      `pnl_share_by_asset` vale `{símbolo: 1.0}` para todas, siempre.
    - **Qué instrumento se midió** sí importa: es lo que le deja detectar que la
      estrategia declarada y el backtest no hablan del mismo mercado. Con eso
      cazó dos tesis (futuros del VIX y curva 2s10s) evaluadas sobre oro.
    """

    def _report(self, simbolo="xauusd"):
        from team_agent.schemas.evaluation import ValidationReport
        return ValidationReport(
            lookahead_columns=[], sharpe_at_1x_costs=1.35, sharpe_at_1_5x_costs=1.2,
            sharpe_at_2x_costs=1.0, plateau_width=0.96, plateau_neighbor_min=0.6,
            wf_profitable_windows=5, wf_total_windows=6, wf_equity_r2=0.9,
            wf_slope_per_trade=0.001, monkey_p_value=0.01, monkey_n_samples=1000,
            deflated_sharpe=0.9, n_optimizer_trials=25,
            expected_max_sharpe_by_chance=0.4,
            pnl_share_by_asset={simbolo: 1.0},
            pnl_share_by_direction={"long": 0.62, "short": 0.38},
            config_sha="sha",
        )

    def test_el_prompt_dice_el_instrumento_pero_no_lo_llama_concentracion(self):
        from team_agent.agents.challenger import build_prompt
        from team_agent.schemas.strategy import OptimizerOutput, StrategyIdea

        idea = StrategyIdea(
            name="x", source="self-generated", type="momentum", rationale="r",
            entry_condition="a", exit_condition="b",
            instruments=["xauusd"], timeframe="1h",
            risk_profile="moderate", regime_fit=["bull"], param_hints={})
        salida = OptimizerOutput(
            strategy_idea=idea, code="...", best_params={"p": 1},
            insample_sharpe=1.5, outsample_sharpe=1.35, n_trials_run=25,
            overfitting_flag=False)

        prompt = build_prompt(salida, self._report())

        # El simbolo SI aparece: sin el no puede detectar que la tesis declarada
        # y el instrumento medido no coinciden.
        assert "xauusd" in prompt
        assert "no describen la tesis" in prompt or "no son evidencia" in prompt

        # Pero NO como reparto ni como concentracion por activo, que siempre
        # valdria 1.0 y seria una tautologia con forma de criterio.
        assert "reparto del PnL por activo" not in prompt
        assert "1.0}" not in prompt

        # La concentracion por direccion SI es propiedad de la estrategia.
        assert "dirección" in prompt and "0.62" in prompt

    def test_el_reparto_por_activo_se_sigue_calculando_y_guardando(self):
        """No se borra del informe: el Portfolio Creator sí lo necesita."""
        r = self._report()
        assert r.pnl_share_by_asset == {"xauusd": 1.0}


class TestElRepartoPorDireccionNoCondenaAUnaEstrategiaSoloLarga:
    """El prompt decía siempre "ganar solo en una dirección puede ser la
    tendencia del activo disfrazada de señal".

    Medido sobre 73 evaluadas, el 81% tiene el PnL en una sola dirección y las
    tres aprobadas son 100% largas: la pista argumentaba contra todo lo que el
    equipo había aprobado (decisions/0058).
    """

    def test_una_sola_direccion_se_declara_diseno_y_no_hallazgo(self, informe_limpio):
        from team_agent.agents.challenger import _bloque_direccion

        texto = _bloque_direccion(
            informe_limpio.model_copy(update={"pnl_share_by_direction": {"Long": 1.0}}))
        assert "NO lo cuentes como concentración" in texto
        assert "disfrazada" not in texto

    def test_y_remite_a_las_cifras_que_si_miden_esa_sospecha(self, informe_limpio):
        """La pregunta legítima —¿es la deriva del activo?— la responden la
        referencia sin habilidad y el monkey test, que están en el mismo
        prompt."""
        from team_agent.agents.challenger import _bloque_direccion

        texto = _bloque_direccion(
            informe_limpio.model_copy(update={"pnl_share_by_direction": {"Long": 1.0}}))
        assert "referencia sin habilidad" in texto and "monkey test" in texto

    def test_con_las_dos_patas_y_una_dominante_si_se_señala(self, informe_limpio):
        from team_agent.agents.challenger import _bloque_direccion

        texto = _bloque_direccion(informe_limpio.model_copy(
            update={"pnl_share_by_direction": {"Long": 0.93, "Short": 0.07}}))
        assert "la otra pata está restando" in texto

    def test_con_las_dos_patas_equilibradas_no_dice_nada(self, informe_limpio):
        from team_agent.agents.challenger import _bloque_direccion

        texto = _bloque_direccion(informe_limpio.model_copy(
            update={"pnl_share_by_direction": {"Long": 0.6, "Short": 0.4}}))
        assert texto.strip().startswith("reparto del PnL")
        assert "restando" not in texto and "NO lo cuentes" not in texto

    def test_el_reparto_sigue_estando_en_el_prompt(self, optimizer_output, informe_limpio):
        """El dato no se oculta: lo que cambia es cómo se le pide leerlo."""
        from team_agent.agents.challenger import build_prompt

        texto = build_prompt(optimizer_output, informe_limpio.model_copy(
            update={"pnl_share_by_direction": {"Long": 1.0}}))
        assert '"Long": 1.0' in texto


class TestElRiskManagerVeContraQueSeCompara:
    """No recibía la referencia sin habilidad, ni el tiempo en mercado, ni los
    drawdowns comparados.

    Con eso vetó una estrategia sobre oro que estaba en mercado un tercio del
    tiempo y superaba en 0,40 a entrar al azar con esa misma exposición: le
    llegó "Sharpe 1,50" y, por la narrativa, un "comprar y mantener dio 1,68"
    suelto (decisions/0066).
    """

    def _informe(self, informe_limpio, **kw):
        base = dict(sharpe_at_1x_costs=1.50, sharpe_referencia=1.68,
                    sharpe_sin_habilidad=1.10, tiempo_en_mercado=0.34,
                    dd_estrategia=-0.12, dd_referencia=-0.24)
        return informe_limpio.model_copy(update={**base, **kw})

    def test_el_prompt_lleva_la_referencia_sin_habilidad(
            self, evaluator_output, informe_limpio):
        texto = risk_prompt(evaluator_output, None, self._informe(informe_limpio))
        assert "ENTRAR AL AZAR con esa misma exposición" in texto
        assert "1.10" in texto

    def test_lleva_el_tiempo_en_mercado_y_los_drawdowns(
            self, evaluator_output, informe_limpio):
        texto = risk_prompt(evaluator_output, None, self._informe(informe_limpio))
        assert "34%" in texto
        assert "-12.0%" in texto and "-24.0%" in texto

    def test_dice_explicitamente_que_batir_el_activo_no_es_el_liston(
            self, evaluator_output, informe_limpio):
        texto = risk_prompt(evaluator_output, None, self._informe(informe_limpio))
        assert "Batir a comprar y mantener NO es el listón" in texto

    def test_dice_que_empatar_con_menos_riesgo_es_aportar(
            self, evaluator_output, informe_limpio):
        texto = risk_prompt(evaluator_output, None, self._informe(informe_limpio))
        assert "es aportar, no quedarse corto" in texto

    def test_es_el_mismo_bloque_que_recibe_el_challenger(
            self, optimizer_output, evaluator_output, informe_limpio):
        """Si los dos roles razonan sobre la misma comparación, no pueden
        discrepar por tener datos distintos."""
        inf = self._informe(informe_limpio)
        del_risk = risk_prompt(evaluator_output, None, inf)
        del_chall = challenger_prompt(optimizer_output, inf)
        for dato in ("1.10", "1.68", "34%"):
            assert dato in del_risk and dato in del_chall

    def test_tolera_que_falten_las_referencias(self, evaluator_output, informe_limpio):
        """Una estrategia de par puede no tener referencia calculada."""
        inf = self._informe(informe_limpio, sharpe_sin_habilidad=None,
                            sharpe_referencia=None, tiempo_en_mercado=None)
        assert "no disponible" in risk_prompt(evaluator_output, None, inf)
