"""El auto-veto partido en dos, y el rastro del debate (decisions/0095).

Hoy `deterministic_veto` mezcla los gates puros con el auto-veto del Challenger.
En `arbitrado` se aplican en momentos distintos: los gates ANTES del debate, el
auto-veto DESPUÉS. En `una_pasada` el resultado tiene que ser el mismo de hoy.
"""

from __future__ import annotations

from team_agent.agents import risk_manager as R
from team_agent.backtesting.sondas import ResultadoSonda
from team_agent.schemas.evaluation import ChallengerOutput, EvaluatorOutput, ObjecionFalsable
from tests.agents.test_challenger_debate import _optimizer, _report


class _LLMFalso:
    """Idéntico en espíritu al `LLMFalso` de test_evaluacion_trio.py: registra
    los prompts que recibió, para poder comprobar qué le llegó de verdad."""

    def __init__(self, respuesta: str):
        self.respuesta = respuesta
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.respuesta


_RISK_APPROVE = ('{"decision":"APPROVE","reason":"resiste el estrés de costes",'
                  '"veto_scope":null,"position_size_hint":0.5}')


def _challenger(verdict="STRONG_REJECT") -> ChallengerOutput:
    return ChallengerOutput(
        overfitting_risk="HIGH", regime_dependency_risk="HIGH",
        cost_fragility_risk="LOW", concentration_risk="LOW",
        decay_risk="LOW", lookahead_risk="LOW",
        overall_verdict=verdict, key_argument="el DSR es cero")


class TestLasDosMitades:
    def test_el_auto_veto_del_challenger_se_puede_pedir_solo(self):
        assert R.auto_veto_challenger(_challenger("STRONG_REJECT"))
        assert not R.auto_veto_challenger(_challenger("WEAK_REJECT"))

    def test_sin_dictamen_no_hay_auto_veto_pero_tampoco_aprobacion(self):
        """La ausencia de objeciones porque nadie objetó no es una aprobación:
        el veto no salta, y el prompt lo dice aparte."""
        assert R.auto_veto_challenger(None) == []

    def test_el_veto_completo_sigue_dando_lo_mismo_que_antes(self):
        """En `una_pasada` nada cambia."""
        motivos = R.deterministic_veto(_report(), _challenger("STRONG_REJECT"),
                                       "1h", 200, 210)
        assert any("de plano" in m for m in motivos)


class TestElRastroDelDebate:
    def _rastro(self, refutada, r1, r2):
        return R.rastro_del_debate(
            ObjecionFalsable(eje="regimen", sonda="subperiodo", parametro=3,
                             umbral=0.8, direccion="por_encima",
                             enunciado="solo funciona en el tramo alcista"),
            ResultadoSonda("subperiodo", 3, 1.4, {}, 211, "peor tramo 1.40"),
            refutada, r1, r2)

    def test_dice_que_pidio_que_salio_y_si_se_retracto(self):
        t = self._rastro(True, "STRONG_REJECT", "NEUTRAL")
        assert "0.8" in t or "0,8" in t
        assert "1.40" in t or "1.4" in t
        assert "STRONG_REJECT" in t and "NEUTRAL" in t

    def test_marca_cuando_sostiene_la_objecion_pese_a_su_propio_criterio(self):
        """Es el dato del que sale la tasa de retractación."""
        t = self._rastro(True, "STRONG_REJECT", "STRONG_REJECT")
        assert "sostuvo" in t.lower()

    def test_no_asegura_ablando_cuando_en_realidad_endurecio(self):
        """El criterio se cumplió (refutada=True) pero la ronda 2 fue MÁS dura
        que la ronda 1 (NEUTRAL -> STRONG_REJECT). El modelo es libre en la
        ronda 2 de razonar sobre lo que quiera, así que esto puede pasar —
        y el rastro no puede decir "ablandó" cuando pasó lo contrario."""
        t = self._rastro(True, "NEUTRAL", "STRONG_REJECT")
        assert "ablandó" not in t.lower()
        assert "endureci" in t.lower()
        assert "NEUTRAL" in t and "STRONG_REJECT" in t

    def test_cuando_el_criterio_no_se_cumple_no_se_habla_de_ablandar_ni_endurecer(self):
        """refutada=False: la objeción quedó respaldada por la medición,
        sea cual sea el movimiento del veredicto — no es lo que se mide acá."""
        t = self._rastro(False, "WEAK_REJECT", "STRONG_REJECT")
        assert "respaldada" in t.lower()
        assert "ablandó" not in t.lower()
        assert "endureci" not in t.lower()

    def test_cuando_no_se_pudo_medir_la_objecion_sigue_en_pie(self):
        """refutada=None: no se pudo correr la sonda o no dio una lectura
        utilizable. Sigue sin resolver, no se ablanda ni se sostiene nada."""
        t = self._rastro(None, "STRONG_REJECT", "STRONG_REJECT")
        assert "no se pudo medir" in t.lower()

    def test_resultado_no_medible_se_dice_asi_no_como_numero(self):
        """resultado.valor=None: la sonda corrió pero no devolvió una cifra
        comparable con el umbral (NaN/infinito, ver ResultadoSonda)."""
        t = R.rastro_del_debate(
            ObjecionFalsable(eje="regimen", sonda="subperiodo", parametro=3,
                             umbral=0.8, direccion="por_encima",
                             enunciado="solo funciona en el tramo alcista"),
            ResultadoSonda("subperiodo", 3, None, {}, 211, "no convergió"),
            None, "STRONG_REJECT", "STRONG_REJECT")
        assert "no medible" in t.lower()

    def test_veredicto_r2_ausente_no_revienta_y_dice_que_r1_sigue_en_pie(self):
        """El centinela que `ejecutar_debate` pasa cuando la ronda 2 no
        dictaminó es `None`. Aquí se usa `"-"` a propósito: la rama que se
        ejercita es «el veredicto cae fuera del Literal de cuatro valores», y
        cualquier llamador que traiga su propio marcador tiene que caer en la
        misma lectura. Antes de este fix, indexar ese string en la escala de
        severidad tiraba `KeyError` y tumbaba la sesión. `refutada=True` sí es
        conocido en este caso: la sonda corre sobre el backtest, no sobre el
        Challenger de ronda 2."""
        t = self._rastro(True, "STRONG_REJECT", "-")
        assert "no produjo un veredicto" in t.lower()
        assert "sigue en pie" in t.lower()
        assert "retiró la objeción" in t.lower()
        assert "ablandó" not in t.lower()
        assert "endureci" not in t.lower()
        assert "sostuvo" not in t.lower()

    def test_veredicto_r2_ausente_con_refutada_false_dice_que_la_prueba_no_la_retiro(self):
        t = self._rastro(False, "WEAK_REJECT", "-")
        assert "no produjo un veredicto" in t.lower()
        assert "sigue en pie" in t.lower()
        assert "no retiró la objeción" in t.lower()
        assert "ablandó" not in t.lower()
        assert "endureci" not in t.lower()
        assert "sostuvo" not in t.lower()

    def test_el_prompt_incluye_el_rastro_cuando_lo_hay(self):
        p = R.build_prompt(_evaluator(), _challenger("NEUTRAL"), _report(),
                           rastro=self._rastro(True, "STRONG_REJECT", "NEUTRAL"))
        assert "subperiodo" in p

    def test_sin_rastro_el_prompt_es_el_de_siempre(self):
        con_defecto = R.build_prompt(_evaluator(), _challenger("NEUTRAL"), _report())
        explicito = R.build_prompt(_evaluator(), _challenger("NEUTRAL"), _report(),
                                   rastro=None)
        assert con_defecto == explicito
        assert "subperiodo" not in con_defecto


# --- Ruling E ------------------------------------------------------------
#
# Lo de arriba solo prueba que el default y el `rastro=None` explícito
# coinciden entre sí: los dos pasan por el mismo código nuevo, así que
# pasarían igual si la interpolación hubiese dejado una línea en blanco de
# más. Lo que de verdad hay que proteger es que en `una_pasada` el prompt no
# cambie NI UN CARÁCTER frente al de antes de esta tarea (49 sesiones ya
# corridas dependen de eso).
#
# `_PROMPT_SIN_RASTRO_ANTES_DEL_CAMBIO` es el texto literal que devolvía
# `build_prompt(_evaluator(), _challenger("NEUTRAL"), _report())` en el
# commit 890cf86 (el HEAD de esta tarea, antes de tocar este archivo — se
# comprobó con `git diff 890cf86 -- team_agent/agents/risk_manager.py` que no
# había ninguna diferencia todavía). Se capturó corriendo esa función tal
# cual estaba, con estas mismas fixtures, y pegando la salida aquí.
_PROMPT_SIN_RASTRO_ANTES_DEL_CAMBIO = """Decide si esta estrategia entra en el portfolio.

Ya superó todos los controles automáticos, así que la pregunta no es si es
válida sino si **merece capital**. Puedes vetarla igualmente si el balance entre
las dos lecturas siguientes no te convence.

LECTURA CUANTITATIVA
resiste el doble de costes y la meseta es ancha

  Sharpe: 2.37   Profit factor: 1.80
  Drawdown máximo: -8.2%   Operaciones: 211
  Diferencia dentro/fuera de muestra: -0.77

LECTURA ADVERSARIAL
  Sobreajuste: HIGH
  Dependencia de régimen: HIGH
  Fragilidad a costes: LOW
  Concentración: LOW
  Lookahead: LOW
  Decay: LOW
  Veredicto: NEUTRAL
  Objeción principal: el DSR es cero

FRENTE A NO HACER NADA
  tiempo dentro del mercado: 31%
  Sharpe de la estrategia: 2.37
  Sharpe de comprar y mantener el mismo activo: 1.71
  Sharpe que daría ENTRAR AL AZAR con esa misma exposición: 0.96
  caída máxima de la estrategia: -8.2%
  caída máxima de comprar y mantener: -24.4%

  **Batir a comprar y mantener NO es el listón.** Una estrategia dentro del
  mercado la mitad del tiempo acumula la mitad del retorno pero solo la raíz de
  la mitad de la volatilidad, así que exigirle el Sharpe completo del activo es
  pedirle habilidad positiva solo para empatar. La comparación que dice si hay
  habilidad es contra **entrar al azar con esa misma exposición**.

  Empatar con el activo estando menos tiempo dentro y con menos caída máxima
  es aportar, no quedarse corto: el capital que no está comprometido queda
  libre y el riesgo asumido es menor.

ROBUSTEZ MEDIDA
  Deflated Sharpe: 0.903   Meseta: 96%
  Sharpe con el doble de costes: 2.27

Responde APPROVE o VETO.

Si vetas, `reason` debe decir **qué** falla, en una frase, de forma que sirva
para no repetir el error. No escribas prohibiciones generales del estilo "evitar
este tipo de estrategia": el motivo se aplicará solo a esta combinación concreta
de idea, activo y timeframe.

`position_size_hint` es el porcentaje del portfolio que sugerirías si apruebas,
entre 0 y 1; deja 0 si vetas."""


class TestElPromptSinRastroContraElTextoLiteralDeAntes:
    def test_no_cambio_ni_un_caracter(self):
        p = R.build_prompt(_evaluator(), _challenger("NEUTRAL"), _report())
        assert p == _PROMPT_SIN_RASTRO_ANTES_DEL_CAMBIO


class TestRunRiskManagerReenviaElRastro:
    """Ruling A cablea `rastro` hasta `run_risk_manager`, pero nada lo cubría
    en aislamiento: los tests del trío nunca lo pasan (esa integración es de
    una tarea de orquestación posterior). Esto fija que, cuando alguien SÍ lo
    pase, llega intacto al prompt que ve el modelo."""

    def test_el_rastro_llega_al_prompt_del_modelo(self):
        rastro = ("RASTRO DEL DEBATE\n  Objeción: solo funciona en el tramo "
                   "alcista\n  Desenlace: su criterio se cumplió y ablandó el veredicto")
        llm = _LLMFalso(_RISK_APPROVE)
        R.run_risk_manager(
            _optimizer(), _evaluator(), _challenger("NEUTRAL"), _report(), llm,
            "xauusd", "1h", n_trades_is=500, n_trades_oos=500, rastro=rastro,
        )
        assert len(llm.prompts) == 1
        assert rastro in llm.prompts[0]

    def test_sin_rastro_el_prompt_que_recibe_el_modelo_no_lo_menciona(self):
        llm = _LLMFalso(_RISK_APPROVE)
        R.run_risk_manager(
            _optimizer(), _evaluator(), _challenger("NEUTRAL"), _report(), llm,
            "xauusd", "1h", n_trades_is=500, n_trades_oos=500,
        )
        assert len(llm.prompts) == 1
        assert "RASTRO DEL DEBATE" not in llm.prompts[0]


def _evaluator():
    return EvaluatorOutput(
        strategy_name="ruptura de oro", sharpe_ratio=2.37, sortino_ratio=3.1,
        max_drawdown=-0.082, calmar_ratio=2.0, profit_factor=1.8,
        expectancy=0.004, win_rate=0.55, total_return=0.36, n_trades=211,
        overfitting_flag=False, insample_vs_outsample_gap=-0.77,
        regime_performance={}, vs_memory_percentile=None,
        narrative="resiste el doble de costes y la meseta es ancha")
