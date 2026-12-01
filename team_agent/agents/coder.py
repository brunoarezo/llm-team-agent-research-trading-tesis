"""[3] Coder — traduce una StrategyIdea a código Python ejecutable.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[3], con el
contrato de decisions/0015 y el gate de lookahead de decisions/0006.

EL PROMPT ES DELIBERADAMENTE PLANO
    No lleva ingeniería de prompt afinada. El repo preview tenía 5.689 líneas de
    instrucciones ajustadas contra Claude durante cuatro meses, y copiarlas
    sesgaría el experimento a favor de Team Claude (decisions/0004). Lo que se
    le da a los cuatro modelos es la misma especificación del contrato, sin
    trucos: lo que varía entre equipos debe ser el modelo, no el prompt.

EL BUCLE DE REINTENTOS DEVUELVE LOS PROBLEMAS, NO SOLO "FALLÓ"
    Cada intento fallido reinyecta la lista completa de problemas encontrados,
    para que el modelo pueda corregirlos de una vez en lugar de uno por vuelta.

ORDEN DE LAS COMPROBACIONES
    Validación sintáctica → compilación → smoke test → scan de lookahead. De la
    más barata a la más cara, y el lookahead antes del Optimizer: mata barato y
    evita gastar 25 ensayos sobre código con fuga.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd

from team_agent.agents.code_contract import (
    compile_strategy, param_space_cubre_hints, smoke_test, smoke_test_par, validate_code)
from team_agent.agents.param_liveness import check_liveness
from team_agent.backtesting.lookahead import detect_lookahead
from team_agent.llm.client import RespuestaTruncada
from team_agent.schemas.strategy import StrategyIdea

MAX_RETRIES = 3

_BLOQUE_CODIGO = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


class LLMClient(Protocol):
    """Costura entre el Coder y el modelo.

    La implementación concreta la fija `config/teams.py` según el equipo. Es lo
    único que cambia entre Team Claude, GPT, Kimi y Mix.
    """

    def complete(self, prompt: str) -> str: ...


@dataclass
class CodingAttempt:
    source: str
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class CoderResult:
    idea: StrategyIdea
    source: str | None
    param_space: dict | None
    attempts: list[CodingAttempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.source is not None

    @property
    def retry_count(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def failure_reason(self) -> str | None:
        if self.ok or not self.attempts:
            return None
        return "; ".join(self.attempts[-1].problems)


CONTRATO_UN_INSTRUMENTO = """CONTRATO — el código debe definir exactamente estas tres cosas. Este es un
ejemplo COMPLETO con dos parámetros; usa los que tu estrategia necesite:

    PARAM_SPACE = {
        "periodo": (5, 30, "int"),
        "umbral": (1.0, 3.0, "float"),
    }

    def indicators(df, periodo, umbral):
        # Devuelve un DataFrame con los valores CONTINUOS intermedios.
        ...

    def generate_signals(df, periodo, umbral):
        # Devuelve la tupla (entradas, salidas), ambas Series booleanas
        # alineadas con df.
        ..."""


CONTRATO_PAR = """CONTRATO — es una estrategia de PAR sobre dos instrumentos. El código debe
definir exactamente estas tres cosas; el ejemplo lleva dos parámetros, usa los
que tu estrategia necesite:

    PARAM_SPACE = {
        "ventana": (20, 200, "int"),
        "umbral_z": (1.0, 3.0, "float"),
    }

    def indicators(df_a, df_b, ventana, umbral_z):
        # Devuelve un DataFrame con los valores CONTINUOS intermedios
        # (el spread, su media, su desviación, el z-score...).
        ...

    def generate_signals(df_a, df_b, ventana, umbral_z):
        # Devuelve CUATRO Series booleanas alineadas con los marcos:
        #   (entradas_largo, salidas_largo, entradas_corto, salidas_corto)
        ...

  LAS SEÑALES DESCRIBEN EL SPREAD, NO CADA PATA
    "Largo" significa **largo el spread**: comprar A y vender B a la vez.
    "Corto" significa lo contrario: vender A y comprar B.

    El motor traduce eso a las dos patas. Tú no emites señales por
    instrumento, y por eso no puedes equivocarte de signo en una pata.

  NOCIONAL IGUAL EN CADA PATA
    Se invierte lo mismo en A que en B. No declares parámetros de ratio de
    cobertura, apalancamiento ni tamaño: se descartarían."""


def _contrato(idea: StrategyIdea) -> str:
    """El contrato que corresponde a esta idea, según cuántos activos declara."""
    return CONTRATO_PAR if len(idea.instruments) >= 2 else CONTRATO_UN_INSTRUMENTO


def _regla_direccion(idea: StrategyIdea) -> str:
    """Solo largo con un instrumento; las dos direcciones con un par.

    La distinción importa: el contrato de un instrumento es solo largo desde
    decisions/0039, porque los modelos escribían estrategias simétricas y la
    pata corta se ejecutaba como compra. En un par la pata corta es
    precisamente el objeto, así que la regla se invierte (decisions/0043).
    """
    if len(idea.instruments) >= 2:
        return (
            "  - Las cuatro series son EXCLUYENTES entre sí: en una misma barra no "
            "puedes\n"
            "    emitir a la vez entrada en largo y entrada en corto del spread. Se "
            "comprueba\n"
            "    y el código que lo haga se descarta."
        )
    return (
        "  - **Solo se opera en largo.** `entries` abre una posición comprada y "
        "`exits`\n"
        "    la cierra; no hay forma de expresar una venta en corto. Si tu tesis es\n"
        "    simétrica —larga en un extremo y corta en el otro—, quédate solo con la\n"
        "    pata larga y deja la otra fuera. Emitir una entrada donde tu tesis diría\n"
        '    "corto" abriría una compra, es decir, lo contrario de lo que quieres.'
    )


def _bloque_stop() -> str:
    """Lo que se le pide al Coder en el brazo `declarado` (decisions/0117)."""
    from team_agent.config.settings import STOP_ATR_MAX, STOP_ATR_N

    return f"""
STOP LOSS (OBLIGATORIO EN ESTA CONFIGURACIÓN)
  Declara, ADEMÁS de PARAM_SPACE, un diccionario aparte:

      STOP_SPACE = {{"stop_atr": (1.0, {STOP_ATR_MAX}, "float")}}

  Es la distancia del stop en múltiplos de ATR de {STOP_ATR_N} barras. El motor
  lo aplica por su cuenta: **no lo implementes tú**, no lo uses dentro de
  `generate_signals` y no lo declares en PARAM_SPACE.

  Va aparte porque `generate_signals` devuelve solo señales booleanas, y el
  stop actúa sobre la posición ya abierta. Si lo pusieras en PARAM_SPACE sería
  un parámetro que no cambia ninguna señal, y el contrato lo rechazaría.

  El máximo que declares no puede pasar de {STOP_ATR_MAX}. Elegí el rango
  pensando en la lógica de TU estrategia: una de reversión a la media necesita
  aguantar que el precio siga yendo en contra antes de revertir, y una de
  ruptura puede cortar mucho antes.

  El stop tiene que llegar a dispararse: si declarás una distancia que el
  precio no alcanza nunca, la estrategia se descarta por stop inerte.
"""


def build_prompt(idea: StrategyIdea, problems: list[str] | None = None,
                 exige_stop: bool = False) -> str:
    """Especificación del contrato. Idéntica para los cuatro equipos.

    `exige_stop` agrega el bloque del brazo `declarado`. Por defecto no lo
    agrega: el brazo de referencia tiene que recibir exactamente el prompt con
    el que se corrieron las 109 sesiones con datos, o la comparación mediría
    dos prompts distintos además de dos motores (decisions/0117).
    """
    base = f"""Escribe una estrategia de trading en Python.

IDEA
  Nombre: {idea.name}
  Tipo: {idea.type}
  Razonamiento: {idea.rationale}
  Entrada: {idea.entry_condition}
  Salida: {idea.exit_condition}
  Instrumentos: {", ".join(idea.instruments)}
  Timeframe: {idea.timeframe}
  Parámetros sugeridos: {json.dumps(idea.param_hints, ensure_ascii=False) if idea.param_hints else "ninguno"}

{_contrato(idea)}
{_bloque_stop() if exige_stop else ""}
REGLAS
  - Los marcos traen las columnas open, high, low, close, volume, indexadas
    por fecha.
  - Las dos funciones declaran los parámetros UNO POR UNO con su nombre real,
    exactamente los mismos que las claves de PARAM_SPACE. No uses `**params`
    ni `**kwargs`: los nombres tienen que ser explícitos para poder verificar
    que coinciden.
  - Solo se pueden importar pandas, numpy y math.
  - `indicators` debe exponer los valores continuos, no solo la señal final:
    es lo que permite detectar el uso de datos futuros.
  - Nunca uses información posterior a la barra actual. En particular, nada de
    `.shift(-n)`, `rolling(center=True)`, `bfill()`, `interpolate()`, ni
    estadísticos calculados sobre la serie completa como `close.max()`.
  - Como máximo 5 parámetros libres, y **cada uno debe cambiar las entradas o
    las salidas**. Se comprueba moviéndolo: si no altera ninguna señal, la
    estrategia se descarta.
{_regla_direccion(idea)}
  - El contrato devuelve señales booleanas: **el tamaño de la posición no forma
    parte de la salida**. El reparto de capital lo decide después la capa de
    portfolio. No declares parámetros que solo escalen la posición —de
    volatilidad objetivo, de apalancamiento, de fracción de capital—: se
    descartarían en silencio y harían caer la estrategia.
  - Elige rangos AMPLIOS y centrados en el valor que consideres razonable. Si el
    valor óptimo queda pegado a un extremo del rango, la estrategia se descarta:
    significa que el rango estaba mal especificado y el óptimo real puede quedar
    fuera. Por ejemplo, si crees que un periodo de 14 es razonable, declara
    (5, 30) y no (14, 20).
  - Si la idea trae parámetros sugeridos, cada uno con valores numéricos tiene
    que aparecer en PARAM_SPACE con ese MISMO nombre y con un rango que cubra
    todos esos valores (mínimo ≤ el menor sugerido, máximo ≥ el mayor). Podés
    ampliarlo; no podés estrecharlo ni desplazarlo. Se comprueba, y el código
    que no lo cumpla se rechaza.

Responde solo con el código, dentro de un bloque ```python."""

    if problems:
        base += "\n\nEl intento anterior falló por:\n" + "\n".join(f"  - {p}" for p in problems)
        base += "\n\nCorrígelos todos."
    return base


def extract_code(response: str) -> str:
    """Saca el código del bloque markdown; si no hay bloque, usa la respuesta."""
    match = _BLOQUE_CODIGO.search(response)
    return (match.group(1) if match else response).strip()


def _check(source: str, *marcos: pd.DataFrame, es_par: bool = False,
          exige_stop: bool = False, param_hints: dict | None = None
          ) -> tuple[list[str], dict | None]:
    """Aplica las comprobaciones en orden de coste creciente."""
    result = validate_code(source)
    if not result.ok:
        return result.problems, None

    try:
        module = compile_strategy(source, es_par=es_par, exige_stop=exige_stop)
    except ValueError as exc:
        return [str(exc)], None

    # Antes del smoke test: comprobar nombres y rangos es gratis, y correr la
    # estrategia sobre una grilla que la idea no pidió no aporta nada
    # (decisions/0145).
    problems = param_space_cubre_hints(module.param_space, param_hints)
    if problems:
        return problems, None

    params = {
        name: (low + high) // 2 if kind == "int" else (low + high) / 2
        for name, (low, high, kind) in module.param_space.items()
    }

    problems = (smoke_test_par(module, *marcos, params) if es_par
                else smoke_test(module, *marcos, params))
    if problems:
        return problems, None

    # Un parámetro que no cambia ninguna señal gasta uno de los cinco
    # permitidos, puede disparar el veto de borde e infla la robustez medida
    # (decisions/0033). Se caza aquí, antes de gastar 25 ensayos en él.
    liveness = check_liveness(module.generate_signals, module.param_space, *marcos)
    if not liveness.ok:
        return [liveness.problem], None

    # El scan corre sobre los indicadores continuos, no sobre la señal final:
    # un umbral booleano puede ocultar la fuga (decisions/0015).
    hits = detect_lookahead(module.indicators, *marcos, **params)
    if hits:
        columnas = sorted({h.column for h in hits})
        return [f"usa datos futuros en {columnas}"], None

    return [], module.param_space


def _sin_traza(_: str) -> None:
    """Por defecto el agente no traza: quien lo llama decide si quiere verlo."""


def run_coder(
    idea: StrategyIdea,
    llm: LLMClient,
    ohlcv: pd.DataFrame,
    max_retries: int = MAX_RETRIES,
    trace=_sin_traza,
    ohlcv_b: pd.DataFrame | None = None,
    exige_stop: bool = False,
) -> CoderResult:
    """Pide el código al modelo y lo valida, reintentando hasta `max_retries`.

    `ohlcv` es la muestra sobre la que se hacen el smoke test y el scan de
    lookahead. Debe pertenecer al in-sample: el Coder no ve el out-of-sample.

    `exige_stop` viaja igual al prompt y a la compilación: es el flag del
    brazo `declarado` (decisions/0117), y las dos puntas tienen que coincidir
    o el contrato le exigiría al código un stop que nunca se le pidió.
    """
    attempts: list[CodingAttempt] = []
    problems: list[str] | None = None

    for intento in range(1, max_retries + 1):
        # Se traza cada intento por separado: antes, varios minutos de
        # reintentos aparecian como una sola linea y no se veia por cual iba
        # (decisions/0026, pendiente declarado).
        trace(f"intento {intento}/{max_retries}: pidiendo codigo...")
        t0 = time.monotonic()
        try:
            source = extract_code(llm.complete(
                build_prompt(idea, problems, exige_stop=exige_stop)))
        except RespuestaTruncada as corte:
            # Se informa del corte, no de las funciones que "faltan": el
            # reintento debe pedir codigo mas corto, no recordar el contrato.
            problems = [str(corte)]
            attempts.append(CodingAttempt(source=corte.parcial, problems=problems))
            trace(f"intento {intento} rechazado: {problems[0][:100]}")
            continue
        trace(f"intento {intento}: {len(source.splitlines())} lineas en "
              f"{time.monotonic() - t0:.0f}s, validando...")
        marcos = (ohlcv,) if ohlcv_b is None else (ohlcv, ohlcv_b)
        problems, param_space = _check(source, *marcos, es_par=ohlcv_b is not None,
                                       exige_stop=exige_stop,
                                       param_hints=idea.param_hints)
        attempts.append(CodingAttempt(source=source, problems=problems))

        if not problems:
            trace(f"intento {intento}: valido, "
                  f"{len(param_space)} parametros {sorted(param_space)}")
            return CoderResult(idea=idea, source=source, param_space=param_space, attempts=attempts)

        for p in problems[:3]:
            trace(f"intento {intento} rechazado: {p[:100]}")

    return CoderResult(idea=idea, source=None, param_space=None, attempts=attempts)
