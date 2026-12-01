"""Contratos de datos entre Evaluator, Challenger y Risk Manager.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, secciones
4.[5] EVALUATOR, 4.[6] CHALLENGER y 4.[7] RISK MANAGER, con la batería de
gates de decisions/0006 y las correcciones de decisions/0009.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ValidationReport(BaseModel):
    """Evidencia determinista sobre una estrategia, calculada ANTES del
    Evaluator y del Challenger y entregada a ambos.

    Es idéntica para los 4 equipos (capa determinista), así que no introduce
    variación entre tratamientos: lo que varía es cómo razona cada modelo
    sobre los mismos números. Que el Challenger la reciba es lo que le permite
    responder sus 6 preguntas con evidencia en lugar de prosa plausible
    (decisions/0009, defecto 3).
    """

    # Gate 1 — scan de lookahead (auto-veto, congelado)
    lookahead_columns: list[str]  # vacío = limpio

    # Gate 2 — estrés de costes (auto-veto, congelado)
    sharpe_at_1x_costs: float
    sharpe_at_1_5x_costs: float
    sharpe_at_2x_costs: float

    # Gate 3 — robustez paramétrica (auto-veto, congelado)
    plateau_width: float | None  # None si no se encontró meseta válida
    plateau_neighbor_min: float | None

    # Gate 4 — walk-forward anclado DENTRO del in-sample (métrica registrada).
    # Nunca reutiliza las 12 ventanas rolling del experimento: eso sería
    # double-dipping contra la evaluación out-of-sample (decisions/0006).
    wf_profitable_windows: int | None
    wf_total_windows: int | None
    wf_equity_r2: float | None  # R² contra recta; bajo = hockey-stick
    wf_slope_per_trade: float | None

    # Gate 5 — monkey test (métrica registrada, NO auto-veto)
    monkey_p_value: float | None
    monkey_n_samples: int | None

    # Gate 6 — sesgo de selección (auto-veto, congelado). Corrige el Sharpe por
    # el número de configuraciones probadas: el máximo esperado bajo la nula
    # crece con los ensayos, así que un Sharpe alto salido de cien intentos no
    # es la evidencia que parece (decisions/0018).
    deflated_sharpe: float | None = None
    n_optimizer_trials: int | None = None
    expected_max_sharpe_by_chance: float | None = None

    # Contraste con no hacer nada (decisions/0039). No veta: batir a comprar y
    # mantener no es requisito de una estrategia suelta —una con menos Sharpe
    # pero poco correlacionada puede mejorar el portfolio, y eso lo juzga el
    # HRP—. Pero sin este dato, el Challenger y el Evaluator tenían que
    # dictaminar sobre el edge sin saber qué habría pasado sin estrategia.
    tiempo_en_mercado: float | None = None
    retorno_referencia: float | None = None
    sharpe_referencia: float | None = None
    # Sharpe que lograria entrar AL AZAR con la misma exposicion: sqrt(f) veces
    # el del activo. Es la referencia justa —exigir el Sharpe completo a una
    # estrategia con 52% de exposicion es pedirle habilidad solo para empatar
    # (decisions/0045).
    sharpe_sin_habilidad: float | None = None
    dd_estrategia: float | None = None
    dd_referencia: float | None = None

    # Evidencia de concentración, para el Challenger
    pnl_share_by_asset: dict[str, float]
    pnl_share_by_direction: dict[str, float]

    # Trazabilidad del pre-registro (decisions/0006)
    config_sha: str


class EvaluatorOutput(BaseModel):
    strategy_name: str
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    profit_factor: float  # la métrica más eficiente en muestra
    expectancy: float
    win_rate: float
    total_return: float
    n_trades: int
    overfitting_flag: bool  # heredado del Optimizer
    insample_vs_outsample_gap: float
    regime_performance: dict  # {"bull": 1.2, "bear": 0.3, "sideways": 0.8}
    vs_memory_percentile: float | None  # None en la sesión 1 (memoria vacía)
    narrative: str


# Los niveles y veredictos son cerrados a propósito. Con `str` plano un modelo
# podría devolver "muy alto" y Pydantic lo aceptaría; con Literal la respuesta
# malformada dispara el reintento en vez de colarse (decisions/0022).
RiskLevel = Literal["HIGH", "MEDIUM", "LOW"]


EjeDeRiesgo = Literal[
    "sobreajuste", "regimen", "costes", "concentracion", "lookahead", "decay"]

# Debe coincidir con `backtesting.sondas.SONDAS`. No se importa de allí para no
# meter una dependencia de los esquemas hacia el motor de backtesting; el test
# `test_el_catalogo_y_las_sondas_nombran_lo_mismo` es lo que impide que se
# bifurquen.
NombreSonda = Literal[
    "subperiodo", "sin_mejores_operaciones", "retardo_de_ejecucion"]

Direccion = Literal["por_encima", "por_debajo"]


class ObjecionFalsable(BaseModel):
    """La objeción del Challenger con su propio criterio de refutación.

    ES EL COMPROMISO PREVIO LO QUE HACE ÚTIL A LA SEGUNDA RONDA
        Sin `umbral` y `direccion`, la ronda 2 sería el Challenger comentando un
        número nuevo, y el más elocuente ganaría — que es exactamente lo que
        decisions/0023 advirtió. Con ellos, el modelo se ata de antemano: dice
        qué resultado lo refutaría *antes* de conocerlo. Es, a escala de una
        objeción, lo mismo que el pre-registro hace con el experimento entero
        (decisions/0006).

        Que el modelo pueda fijar un umbral acomodaticio no se previene, se
        mide: queda registrado junto al valor que devolvió la sonda, así que un
        patrón de umbrales laxos es visible en los datos y es en sí mismo un
        resultado sobre el modelo.
    """

    eje: EjeDeRiesgo = Field(description="cuál de los seis riesgos está en disputa")
    sonda: NombreSonda = Field(description="qué medición resuelve la objeción")
    parametro: int | None = Field(
        default=None, description="el argumento de la sonda; null si no lleva")
    umbral: float = Field(description="el valor frontera")
    direccion: Direccion = Field(
        description="de qué lado del umbral queda REFUTADA la objeción")
    enunciado: str = Field(description="la objeción en una frase")


class DictamenAdversarial(BaseModel):
    """Los seis ejes y el veredicto: el dictamen del Challenger de siempre.

    EXISTE PARA QUE EL BRAZO DE REFERENCIA NO CAMBIE DE PROMPT
        `ask_structured` renderiza el esquema del modelo que se le pide y lo
        pega al final del prompt. Si `una_pasada` pidiera `ChallengerOutput`,
        el prompt de la condición de referencia llevaría el sub-esquema entero
        de `ObjecionFalsable` —las sondas, el umbral, la dirección— aunque el
        texto del prompt no mencionara nada de eso, y las 49 sesiones ya
        corridas dejarían de ser comparables. Se pide esta clase base cuando el
        modo no pide objeción, y sus campos son exactamente los que
        `ChallengerOutput` tenía antes de decisions/0095: el esquema que se le
        enseña al modelo es byte a byte el de entonces.

        No añadir campos aquí sin querer cambiar el brazo de referencia.
    """

    overfitting_risk: RiskLevel
    regime_dependency_risk: RiskLevel
    cost_fragility_risk: RiskLevel
    concentration_risk: RiskLevel
    decay_risk: RiskLevel
    lookahead_risk: RiskLevel
    overall_verdict: Literal["STRONG_REJECT", "WEAK_REJECT", "NEUTRAL", "SUPPORT"]
    key_argument: str = Field(description="la objeción más fuerte, en una sola frase")


class ChallengerOutput(DictamenAdversarial):
    """El dictamen más la objeción falsable del brazo `arbitrado`.

    Es el tipo que circula por todo el sistema en los dos brazos: en
    `una_pasada` se reconstruye desde `DictamenAdversarial` con
    `objecion=None`, para que ningún consumidor tenga que saber en qué modo
    corre la sesión.
    """

    # Solo en el brazo `arbitrado` (decisions/0095). `None` significa dos cosas
    # distinguibles por el modo de la sesión: en `una_pasada` no se pidió; en
    # `arbitrado`, el Challenger no supo proponer una prueba que la resolviera,
    # y esa proporción es un dato sobre el rol adversarial.
    objecion: ObjecionFalsable | None = None


class RiskManagerOutput(BaseModel):
    decision: Literal["APPROVE", "VETO"]
    reason: str = Field(description="qué falla concretamente, en una frase")
    # Scope acotado del veto: nunca veta una familia entera, solo la
    # combinación concreta evaluada (decisions/0007).
    veto_scope: dict | None = None
    position_size_hint: float | None = Field(
        default=None, description="fracción del portfolio sugerida, entre 0 y 1"
    )
