"""El Challenger en el brazo `arbitrado` (decisions/0095).

El test que más importa es el primero: en `una_pasada` el prompt tiene que ser
IDÉNTICO al de hoy. Si cambiara una coma, las 49 sesiones ya corridas dejarían
de ser comparables con las nuevas y el brazo no mediría el debate sino el
cambio de prompt.
"""

from __future__ import annotations

from team_agent.agents import challenger as C
from team_agent.backtesting.sondas import ResultadoSonda
from team_agent.schemas.evaluation import ObjecionFalsable, ValidationReport
from team_agent.schemas.strategy import OptimizerOutput, StrategyIdea


def _idea() -> StrategyIdea:
    return StrategyIdea(
        name="ruptura de oro", source="self-generated", type="trend_following",
        rationale="la ruptura de máximos con freno por volatilidad",
        entry_condition="cierre sobre el máximo de 20",
        exit_condition="cierre bajo el mínimo de 10",
        instruments=["xauusd"], timeframe="1h", risk_profile="moderate",
        regime_fit=["trending"], param_hints={})


def _optimizer() -> OptimizerOutput:
    return OptimizerOutput(
        strategy_idea=_idea(), code="-", best_params={"n": 20},
        insample_sharpe=1.6, outsample_sharpe=2.37,
        n_trials_run=25, overfitting_flag=False)


def _report() -> ValidationReport:
    return ValidationReport(
        lookahead_columns=[], sharpe_at_1x_costs=2.37,
        sharpe_at_1_5x_costs=2.3, sharpe_at_2x_costs=2.27,
        plateau_width=0.96, plateau_neighbor_min=0.5,
        wf_profitable_windows=4, wf_total_windows=5,
        wf_equity_r2=0.9, wf_slope_per_trade=0.01,
        monkey_p_value=0.0, monkey_n_samples=200,
        deflated_sharpe=0.903, n_optimizer_trials=25,
        expected_max_sharpe_by_chance=0.64,
        tiempo_en_mercado=0.314, retorno_referencia=0.5,
        sharpe_referencia=1.71, sharpe_sin_habilidad=0.96,
        dd_estrategia=-0.082, dd_referencia=-0.244,
        pnl_share_by_asset={"xauusd": 1.0},
        pnl_share_by_direction={"largos": 1.0},
        config_sha="abc123")


class TestUnaPasadaNoCambia:
    def test_el_prompt_por_defecto_es_el_de_siempre(self):
        """El defecto de la firma tiene que ser `una_pasada`: si alguien llama
        sin el argumento, corre la condición de referencia."""
        assert C.build_prompt(_optimizer(), _report()) == \
            C.build_prompt(_optimizer(), _report(), "una_pasada")

    def test_una_pasada_no_menciona_las_sondas(self):
        p = C.build_prompt(_optimizer(), _report(), "una_pasada")
        for sonda in ("subperiodo", "sin_mejores_operaciones",
                      "retardo_de_ejecucion", "umbral"):
            assert sonda not in p


# El esquema que `ask_structured` pegaba al final del prompt del Challenger
# ANTES de decisions/0095, renderizado desde el `ChallengerOutput` de c7f9d15.
# Está clavado a mano y no derivado de ningún modelo actual a propósito: si se
# calculara desde el código, cualquier cambio en el modelo se propagaría al
# valor esperado y el test no podría detectarlo.
HINT_DE_SIEMPRE = """{
  "overfitting_risk": 'HIGH' | 'MEDIUM' | 'LOW',
  "regime_dependency_risk": 'HIGH' | 'MEDIUM' | 'LOW',
  "cost_fragility_risk": 'HIGH' | 'MEDIUM' | 'LOW',
  "concentration_risk": 'HIGH' | 'MEDIUM' | 'LOW',
  "decay_risk": 'HIGH' | 'MEDIUM' | 'LOW',
  "lookahead_risk": 'HIGH' | 'MEDIUM' | 'LOW',
  "overall_verdict": 'STRONG_REJECT' | 'WEAK_REJECT' | 'NEUTRAL' | 'SUPPORT',
  "key_argument": str  # la objeción más fuerte, en una sola frase
}"""


# El TEXTO del prompt del Challenger en `una_pasada`, clavado a mano por el
# mismo motivo que `HINT_DE_SIEMPRE`: derivarlo de `C.build_prompt(...)` haría
# que un cambio en el cuerpo del prompt se propagara a la expectativa y el
# test pasara en verde justo cuando debería fallar. Es la comparabilidad con
# las 49 sesiones ya corridas lo que se está fijando, así que el valor
# esperado no puede salir del código que se está comprobando.
#
# Si este test cae, la pregunta NO es "¿cómo actualizo la constante?" sino
# "¿el brazo de referencia sigue siendo comparable con lo ya corrido?".
# Cambiar este literal es declarar que la respuesta es que no.
#
# Depende también de `_optimizer()` y `_report()`: las cifras del bloque de
# evidencia salen de esas dos fixtures.
TEXTO_DE_SIEMPRE = """\
Tu tarea es encontrar RAZONES PARA RECHAZAR esta estrategia de trading.

No la evalúes de forma equilibrada: tu papel es adversarial. Otro agente ya se
ocupa de medir sus virtudes. Si la estrategia es sólida, dilo, pero solo después
de haber buscado en serio dónde falla.

ESTRATEGIA
  ruptura de oro
  Tipo: trend_following
  Entrada: cierre sobre el máximo de 20
  Salida: cierre bajo el mínimo de 10
  Parámetros elegidos: {'n': 20}
  Sharpe dentro de muestra: 1.60
  Sharpe fuera de muestra: 2.37

EVIDENCIA MEDIDA
SOBREAJUSTE
  ancho de meseta: 96% de la malla supera el piso
  R² de la curva de equity: 0.900  (1.0 = ganancia regular; bajo = todo salió de unas pocas operaciones)
  Deflated Sharpe: 0.903 tras 25 configuraciones probadas
  Sharpe que cabría esperar por azar con esos ensayos: 0.640

DEPENDENCIA DE RÉGIMEN
  ventanas rentables: 4/5

FRAGILIDAD A COSTES
  Sharpe con costes 1x: 2.37
  Sharpe con costes 1.5x: 2.30
  Sharpe con costes 2x: 2.27

FRENTE A NO HACER NADA
  tiempo dentro del mercado: 31%
  Sharpe de la estrategia: 2.37
  Sharpe de comprar y mantener el mismo activo: 1.71
  Sharpe que daría ENTRAR AL AZAR con esa misma exposición: 0.96
  caída máxima de la estrategia: -8.2%
  caída máxima de comprar y mantener: -24.4%

  La comparación que dice si hay habilidad es contra **entrar al azar con la
  misma exposición**, no contra el activo entero: una estrategia dentro del
  mercado la mitad del tiempo acumula la mitad del retorno pero solo la raíz de
  la mitad de la volatilidad, así que exigirle el Sharpe completo del activo es
  pedirle habilidad positiva solo para empatar.

  Un retorno menor que el del activo no la descalifica si a cambio reduce la
  caída máxima: eso es reducir riesgo, y es una forma legítima de aportar.

INSTRUMENTO SOBRE EL QUE SE MIDIÓ TODO LO ANTERIOR
  xauusd
  Si la estrategia declarada opera otro activo, otro mercado o varios a la vez,
  las cifras de arriba no describen la tesis y no son evidencia de nada.

CONCENTRACIÓN POR DIRECCIÓN
  reparto del PnL entre largos y cortos: {"largos": 1.0}
  Opera en una sola dirección (largos), así que ese 100% es su diseño,
  no un hallazgo: NO lo cuentes como concentración. Si lo que sospechas
  es que solo está capturando la deriva del activo, la respuesta está en
  la referencia sin habilidad y en el monkey test de más arriba, que
  miden exactamente eso.

LOOKAHEAD
  columnas que usan datos futuros: ninguna

DECAY
  pendiente de la equity por operación: 0.010
  monkey test: p = 0.000 sobre 200 estrategias aleatorias
  (p alto = el azar reproduce este resultado con facilidad)

Evalúa cada uno de los seis riesgos como "HIGH", "MEDIUM" o "LOW", apoyándote en
los números de arriba y no en impresiones generales. Después emite un veredicto:
  STRONG_REJECT — hay un defecto que invalida la estrategia
  WEAK_REJECT   — hay dudas serias pero no concluyentes
  NEUTRAL       — no encuentras motivos claros en ninguna dirección
  SUPPORT       — buscaste fallos y la estrategia resiste

`key_argument` debe ser tu objeción más fuerte en una sola frase, o el motivo por
el que no encontraste ninguna."""

DICTAMEN = """{"overfitting_risk":"LOW","regime_dependency_risk":"LOW",
"cost_fragility_risk":"LOW","concentration_risk":"LOW","decay_risk":"LOW",
"lookahead_risk":"LOW","overall_verdict":"NEUTRAL","key_argument":"pasa"}"""


# El mismo dictamen, pero válido como `ChallengerOutput`: en `arbitrado` el
# modelo pedido lleva el campo `objecion`.
DICTAMEN_CON_OBJECION = DICTAMEN[:-1] + ''',"objecion":null}'''


class _LLMQueFallaYLuegoAcierta:
    """Falla el formato unas cuantas veces y luego responde bien.

    Hace falta un cliente así para ejercitar la rama que importa: con una
    respuesta ilegible en TODOS los intentos, `ask_structured` agota los
    reintentos, devuelve `value=None` y `run_challenger` sale por el retorno
    temprano — la reconstrucción del `ChallengerOutput` no llega a correr.
    """

    def __init__(self, fallos: int, respuesta: str | None = None):
        self.restantes, self.respuesta = fallos, respuesta or DICTAMEN
        self.prompts: list[str] = []

    def complete(self, prompt: str, **kw) -> str:
        self.prompts.append(prompt)
        if self.restantes > 0:
            self.restantes -= 1
            return "esto no es JSON"
        return self.respuesta


class _LLMQueGuardaElPrompt:
    def __init__(self, respuesta: str = DICTAMEN):
        self.respuesta, self.prompts = respuesta, []

    def complete(self, prompt: str, **kw) -> str:
        self.prompts.append(prompt)
        return self.respuesta


class TestElPromptQueDeVerdadLLegaAlModelo:
    """`build_prompt` NO es el prompt.

    `ask_structured` le pega el esquema renderizado del modelo pedido, así que
    fijar la salida de `build_prompt` deja fuera justo la parte que depende del
    modelo Pydantic. Cuando `ChallengerOutput` ganó el campo `objecion`, el
    prompt de `una_pasada` empezó a llevar el sub-esquema entero de la objeción
    —las tres sondas, el umbral, la dirección— sin que ningún test lo viera.
    Estos tests miran lo que recibe `llm.complete`.
    """

    def _prompt_de(self, modo: str) -> str:
        llm = _LLMQueGuardaElPrompt()
        C.run_challenger(_optimizer(), _report(), llm, modo)
        assert len(llm.prompts) == 1, "un dictamen bien formado no se reintenta"
        return llm.prompts[0]

    def test_en_una_pasada_el_esquema_es_el_de_antes_de_0095(self):
        """Es LA condición de comparabilidad con las 49 sesiones corridas."""
        assert HINT_DE_SIEMPRE in self._prompt_de("una_pasada")

    def test_en_una_pasada_la_objecion_no_se_cuela_por_el_esquema(self):
        p = self._prompt_de("una_pasada")
        for palabra in ("objecion", "subperiodo", "sin_mejores_operaciones",
                        "retardo_de_ejecucion", "umbral", "direccion",
                        "por_encima", "REFUTADA"):
            assert palabra not in p, (
                f"{palabra!r} llegó al prompt del brazo de referencia")

    def test_en_una_pasada_el_prompt_entero_es_el_de_antes(self):
        """No solo el esquema: el texto completo que sale hacia el modelo."""
        esperado = "\n".join([
            TEXTO_DE_SIEMPRE,
            "",
            "Responde ÚNICAMENTE con un objeto JSON con esta forma exacta:",
            HINT_DE_SIEMPRE,
            "",
            "Sin texto antes ni después. Sin explicaciones.",
        ])
        assert self._prompt_de("una_pasada") == esperado

    def test_en_arbitrado_el_esquema_si_pide_la_objecion(self):
        """La contraparte: en el brazo nuevo el sub-esquema tiene que estar,
        o el modelo no sabría qué forma darle a la objeción."""
        p = self._prompt_de("arbitrado")
        assert '"objecion"' in p
        assert "'subperiodo' | 'sin_mejores_operaciones' | 'retardo_de_ejecucion'" in p

    def test_los_dos_brazos_devuelven_el_mismo_tipo(self):
        """`una_pasada` pide `DictamenAdversarial` pero devuelve
        `ChallengerOutput`: ningún consumidor aguas abajo sabe en qué modo
        corre la sesión."""
        from team_agent.schemas.evaluation import ChallengerOutput
        for modo in ("una_pasada", "arbitrado"):
            r = C.run_challenger(_optimizer(), _report(),
                                 _LLMQueGuardaElPrompt(), modo)
            assert isinstance(r.value, ChallengerOutput), modo
            assert r.value.objecion is None
            assert r.value.overall_verdict == "NEUTRAL"

    def test_sin_dictamen_no_se_inventa_uno(self):
        """Cuando el formato falla en todos los intentos, `run_challenger` sale
        por el retorno temprano: `value is None` y la reconstrucción ni se
        intenta. NO cubre `format_failures` — ver el test de abajo."""
        llm = _LLMQueGuardaElPrompt("esto no es JSON")
        r = C.run_challenger(_optimizer(), _report(), llm, "una_pasada")
        assert r.value is None and r.format_failures > 0 and r.problems

    def test_el_fallo_de_formato_sobrevive_a_la_reconstruccion(self):
        """LA rama que hay que cubrir, y la que el test de arriba NO toca.

        En `una_pasada` el modelo devuelve un `DictamenAdversarial`, así que
        `run_challenger` reconstruye un `ChallengerOutput` con `replace(...)`.
        Escrito como una mutación, o como un `StructuredResult` nuevo, el
        `format_failures` acumulado se perdería — y es una medida comparable
        entre equipos (decisions/0022), no ruido de implementación.

        Hace falta que el modelo FALLE y LUEGO ACIERTE: con un fallo total no
        hay valor que reconstruir y esta línea nunca se ejecuta.
        """
        from team_agent.schemas.evaluation import ChallengerOutput

        llm = _LLMQueFallaYLuegoAcierta(fallos=2)
        r = C.run_challenger(_optimizer(), _report(), llm, "una_pasada")
        assert len(llm.prompts) == 3, "dos fallos y el acierto"
        assert isinstance(r.value, ChallengerOutput), (
            "el brazo de referencia devuelve el mismo tipo que el otro")
        assert r.value.objecion is None
        assert r.format_failures == 2, (
            "la reconstrucción se llevó por delante la cuenta de fallos")

    def test_en_arbitrado_la_cuenta_es_la_misma(self):
        """La referencia con la que se compara: en `arbitrado` no hay
        reconstrucción, así que ahí `format_failures` nunca estuvo en riesgo.
        Si los dos brazos no contaran igual, la tasa por equipo mediría el
        brazo y no el modelo."""
        llm = _LLMQueFallaYLuegoAcierta(fallos=2, respuesta=DICTAMEN_CON_OBJECION)
        r = C.run_challenger(_optimizer(), _report(), llm, "arbitrado")
        assert r.format_failures == 2 and r.value is not None


class TestArbitradoPideElCompromiso:
    def test_el_prompt_ofrece_las_tres_sondas(self):
        p = C.build_prompt(_optimizer(), _report(), "arbitrado")
        assert "subperiodo" in p
        assert "sin_mejores_operaciones" in p
        assert "retardo_de_ejecucion" in p

    def test_el_prompt_exige_decir_que_lo_refutaria(self):
        p = C.build_prompt(_optimizer(), _report(), "arbitrado")
        assert "umbral" in p and "retirar" in p.lower()

    def test_lo_que_ya_habia_sigue_estando(self):
        """El bloque de evidencia no cambia entre brazos: si cambiara, el
        ablation mediría el prompt y no el debate."""
        una, arb = (C.build_prompt(_optimizer(), _report(), m)
                    for m in ("una_pasada", "arbitrado"))
        assert una in arb, "el prompt de arbitrado debe ser el de siempre MÁS el menú"


class TestLaRondaDos:
    def _objecion(self):
        return ObjecionFalsable(
            eje="regimen", sonda="subperiodo", parametro=3,
            umbral=0.8, direccion="por_encima",
            enunciado="solo funciona en el último tramo alcista")

    def _resultado(self, valor=1.4):
        return ResultadoSonda("subperiodo", 3, valor,
                              {"tramo_1": 1.4, "tramo_2": 2.0, "tramo_3": 2.9},
                              211, "Sharpe por subperíodo: 1.40, 2.00, 2.90")

    def test_el_prompt_le_recuerda_su_propio_umbral(self):
        p = C.build_prompt_ronda2(_optimizer(), _report(), self._objecion(),
                                  self._resultado(), refutada=True)
        assert "0.8" in p or "0,8" in p
        assert "1.40" in p or "1.4" in p

    def test_dice_explicitamente_que_su_criterio_se_cumplio(self):
        p = C.build_prompt_ronda2(_optimizer(), _report(), self._objecion(),
                                  self._resultado(), refutada=True)
        assert "se cumplió" in p or "se cumplio" in p

    def test_cuando_no_se_pudo_medir_no_dice_que_este_refutada(self):
        """Una objeción no medida sigue en pie."""
        p = C.build_prompt_ronda2(_optimizer(), _report(), self._objecion(),
                                  self._resultado(None), refutada=None)
        assert "no se pudo medir" in p
        assert "se cumplió" not in p

    def test_conserva_la_evidencia_de_la_ronda_1(self):
        """Espejo de `test_conserva_las_metricas_de_la_ronda_1` del Evaluator.

        `ask_structured` hace una llamada sin estado: lo que no vaya en este
        prompt, el modelo no lo tiene. Se le pide el dictamen COMPLETO —los
        seis riesgos y el veredicto—, así que sin la estrategia, los Sharpes y
        el informe estaría calificando `cost_fragility_risk` sin una sola cifra
        de costes delante, y de esa ronda 2 sale la tasa de retractación que
        0095 mide.
        """
        p = C.build_prompt_ronda2(_optimizer(), _report(), self._objecion(),
                                  self._resultado(), refutada=True)
        assert "ruptura de oro" in p, "no ve la estrategia que juzga"
        assert "2.37" in p, "no ve los Sharpes de coste"
        assert "FRAGILIDAD A COSTES" in p, "no ve el ValidationReport"

    def test_la_ronda_2_no_vuelve_a_ofrecer_el_menu_de_sondas(self):
        """La prueba ya se corrió: reabrir el menú invitaría a pedir otra."""
        p = C.build_prompt_ronda2(_optimizer(), _report(), self._objecion(),
                                  self._resultado(), refutada=True)
        assert "sin_mejores_operaciones" not in p
        assert "retardo_de_ejecucion" not in p

    def test_no_le_muestra_la_narrativa_del_evaluator(self):
        """decisions/0023: si leyera al Evaluator, la tasa de desacuerdo dejaría
        de medir dos lecturas independientes."""
        p = C.build_prompt_ronda2(_optimizer(), _report(), self._objecion(),
                                  self._resultado(), refutada=True)
        assert "evaluator" not in p.lower()
