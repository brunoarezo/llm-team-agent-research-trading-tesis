"""Contrato del código que genera el Coder, y su validación.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[3] y
decisions/0015 (el Coder debe exponer los indicadores intermedios).

QUÉ DEBE DEFINIR EL CÓDIGO GENERADO

    PARAM_SPACE = {"periodo": (5, 30, "int")}

    def indicators(df, periodo):
        '''Valores continuos intermedios.'''
        return pd.DataFrame({"rsi": ...})

    def generate_signals(df, periodo):
        '''Devuelve (entradas, salidas) booleanas.'''
        return entradas, salidas

POR QUÉ SE EXIGEN LOS INDICADORES ADEMÁS DE LA SEÑAL
    El detector de lookahead compara el valor calculado con el frame completo
    contra el truncado. Sobre un booleano, el umbral puede ocultar la fuga: en
    `close / close.max() > 0.3` el denominador usa el futuro y sin embargo
    ambas versiones dan `True` casi siempre. Sobre valores continuos la
    discrepancia aparece siempre (decisions/0015).

SOBRE LA VALIDACIÓN
    Es una **mitigación, no un sandbox**. Comprueba el árbol sintáctico antes de
    ejecutar nada y rechaza importaciones fuera de la lista blanca, acceso a
    archivos y red, y las construcciones que permiten evadir esas comprobaciones
    (`exec`, `eval`, `__import__`, atributos con doble guion bajo).

    Es proporcionado al contexto: el código lo genera un modelo a partir de
    nuestros propios prompts, así que el riesgo realista es el accidente —un
    bucle infinito, una lectura de disco— y no un ataque. Un aislamiento fuerte
    exigiría contenedores y no está justificado aquí.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from team_agent.config.settings import OPTIMIZER_CONFIG
from team_agent.logging_setup import get_logger

log = get_logger("code_contract")

# Lo único que una estrategia necesita importar.
ALLOWED_IMPORTS = frozenset({"pandas", "numpy", "math"})

# Nombres que permiten evadir la validación o tocar el sistema.
FORBIDDEN_NAMES = frozenset(
    {
        "exec", "eval", "compile", "__import__", "open", "input",
        "globals", "locals", "vars", "getattr", "setattr", "delattr",
        "breakpoint", "memoryview",
    }
)

REQUIRED_FUNCTIONS = ("indicators", "generate_signals")
PARAM_SPACE_NAME = "PARAM_SPACE"
VALID_PARAM_KINDS = frozenset({"int", "float"})
STOP_SPACE_NAME = "STOP_SPACE"
STOP_PARAM = "stop_atr"


@dataclass
class StrategyModule:
    """Código validado y compilado, listo para optimizar y backtestear."""

    param_space: dict
    indicators: Callable[..., pd.DataFrame]
    # Con un instrumento devuelve (entradas, salidas); con un par, las cuatro
    # series del spread: (ent_largo, sal_largo, ent_corto, sal_corto).
    generate_signals: Callable[..., tuple]
    source: str
    es_par: bool = False
    # El eje del MOTOR, separado de `param_space` a propósito: el stop no
    # cambia ninguna señal, así que en PARAM_SPACE sería un parámetro muerto y
    # `param_liveness` lo mataría (decisions/0033, 0116).
    stop_space: dict | None = None


@dataclass
class ValidationResult:
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


class _Inspector(ast.NodeVisitor):
    """Recorre el árbol buscando lo que no debería estar."""

    def __init__(self) -> None:
        self.problems: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root not in ALLOWED_IMPORTS:
                self.problems.append(f"importación no permitida: {alias.name!r}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        root = (node.module or "").split(".")[0]
        if root not in ALLOWED_IMPORTS:
            self.problems.append(f"importación no permitida: from {node.module!r}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            self.problems.append(f"uso prohibido de {node.id!r}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Los atributos con doble guion bajo permiten alcanzar el intérprete.
        if node.attr.startswith("__") and node.attr.endswith("__"):
            self.problems.append(f"acceso a atributo interno: {node.attr!r}")
        self.generic_visit(node)


def _check_param_space(space: object, exige_stop: bool = False) -> list[str]:
    problems: list[str] = []
    if not isinstance(space, dict):
        return [f"{PARAM_SPACE_NAME} debe ser un diccionario, es {type(space).__name__}"]
    if not space:
        return [f"{PARAM_SPACE_NAME} está vacío"]

    # El propio prompt del Coder pide como máximo 5 (decisions/0019): la
    # complejidad de un modelo crece exponencialmente con sus parámetros. Sin
    # este chequeo aquí, una violación del contrato solo se descubría al
    # llegar al Optimizer, que la revienta con un ValueError sin capturar: la
    # idea se pierde como "error no controlado" -- excluida del análisis del
    # embudo -- cuando en realidad es un fallo del Coder, tan real como
    # cualquier otro que sí cuenta (decisions/0099).
    max_params = OPTIMIZER_CONFIG["max_params"]
    if len(space) > max_params:
        problems.append(
            f"{PARAM_SPACE_NAME} declara {len(space)} parámetros, el máximo es "
            f"{max_params}"
        )

    # `stop_atr` es un nombre reservado del MOTOR **solo en el brazo que exige
    # stop** (decisions/0117). Ahí `run_optimizer` arma su espacio de búsqueda
    # como `{**param_space, **stop_space}` para sondear los dos ejes juntos, y
    # si `PARAM_SPACE` también trajera una clave `stop_atr` esa unión la
    # pisaría en silencio con la del stop: el rango que el Coder puso a
    # propósito para su parámetro de señal desaparecería sin ningún error. Ahí
    # además el prompt del Coder anuncia el nombre reservado, así que el
    # rechazo es legible para el modelo y no le quema reintentos a ciegas.
    #
    # Fuera de ese brazo el nombre NO está reservado, y reservarlo igual fue un
    # error caro: 12 de las 105 estrategias aprobadas usan `stop_atr` como
    # parámetro de señal, y el chequeo incondicional las dejó sin poder
    # recompilar —rompiendo `verificar_mt5.py`, `recalcular_referencia.py` y los
    # notebooks— además de cambiar el contrato del brazo de referencia contra el
    # que se corrieron las 109 sesiones. La colisión real que el chequeo temía
    # no puede ocurrir sin `stop_space`, y el `pop` de `_measure` ya está
    # condicionado a `usa_stop`.
    if exige_stop and STOP_PARAM in space:
        problems.append(
            f"{PARAM_SPACE_NAME} no puede declarar {STOP_PARAM!r}: es un nombre "
            f"reservado para la distancia de stop que aplica el motor "
            f"(decisions/0117), y usarlo también como parámetro de señal lo "
            f"haría chocar con {STOP_SPACE_NAME} en silencio. Usá otro nombre "
            f"para este parámetro."
        )

    for name, spec in space.items():
        if not isinstance(spec, (tuple, list)) or len(spec) != 3:
            problems.append(f"{name!r}: se esperaba (mínimo, máximo, tipo)")
            continue
        low, high, kind = spec
        if kind not in VALID_PARAM_KINDS:
            problems.append(f"{name!r}: tipo {kind!r} no soportado, usar {sorted(VALID_PARAM_KINDS)}")
        if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
            problems.append(f"{name!r}: los límites deben ser numéricos")
        elif low >= high:
            problems.append(f"{name!r}: el mínimo ({low}) no es menor que el máximo ({high})")
    return problems


def _check_stop_space(space: object) -> list[str]:
    """Valida el eje de stop: una sola clave, y un tope que no se pueda estirar."""
    from team_agent.config.settings import STOP_ATR_MAX

    if not isinstance(space, dict):
        return [f"{STOP_SPACE_NAME} debe ser un diccionario, es {type(space).__name__}"]
    if set(space) != {STOP_PARAM}:
        return [f"{STOP_SPACE_NAME} debe declarar exactamente {STOP_PARAM!r}, "
                f"declara {sorted(space)}"]

    spec = space[STOP_PARAM]
    if not isinstance(spec, (tuple, list)) or len(spec) != 3:
        return [f"{STOP_PARAM!r}: se esperaba (mínimo, máximo, tipo)"]
    low, high, kind = spec
    problems = []
    if kind != "float":
        problems.append(f"{STOP_PARAM!r}: el tipo debe ser 'float', es {kind!r}")
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        problems.append(f"{STOP_PARAM!r}: los límites deben ser numéricos")
    elif low <= 0:
        problems.append(f"{STOP_PARAM!r}: el mínimo debe ser mayor que 0, es {low}")
    elif low >= high:
        problems.append(f"{STOP_PARAM!r}: el mínimo ({low}) no es menor que el máximo ({high})")
    elif high > STOP_ATR_MAX:
        # Sin este tope, un tercio de las estrategias elige el stop en el
        # extremo ancho de su rango, donde no se dispara nunca (decisions/0117).
        problems.append(
            f"{STOP_PARAM!r}: el máximo declarado ({high}) supera el máximo "
            f"permitido ({STOP_ATR_MAX})")
    return problems


# Los dos marcos que puede tener una estrategia. La forma la decide cuántos
# instrumentos declara la idea, no el modelo: así el contrato que se le enseña
# al Coder y el que se le exige son siempre el mismo (decisions/0043).
ARG_UN_INSTRUMENTO = ("df",)
ARG_PAR = ("df_a", "df_b")


def validate_code(source: str) -> ValidationResult:
    """Comprueba el código SIN ejecutarlo. Lista vacía de problemas = válido."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return ValidationResult([f"error de sintaxis en la línea {exc.lineno}: {exc.msg}"])

    inspector = _Inspector()
    inspector.visit(tree)
    problems = list(inspector.problems)

    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for required in REQUIRED_FUNCTIONS:
        if required not in defined:
            problems.append(f"falta la función obligatoria {required!r}")

    assigned = {
        t.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    if PARAM_SPACE_NAME not in assigned:
        problems.append(f"falta {PARAM_SPACE_NAME}")

    return ValidationResult(problems)


def compile_strategy(source: str, es_par: bool = False,
                     exige_stop: bool = False) -> StrategyModule:
    """Valida y compila el código en un espacio de nombres restringido.

    Levanta `ValueError` con todos los problemas encontrados, no solo el
    primero: así el Coder puede corregirlos de una vez en su reintento.

    `exige_stop` lo activa el brazo del experimento que exige declarar la
    distancia de stop (decisions/0117); el resto de los llamadores queda
    igual porque el valor por defecto no la pide. Además de exigir
    `STOP_SPACE`, es lo único que reserva el nombre `stop_atr` dentro de
    `PARAM_SPACE`: fuera del brazo ese nombre sigue siendo un parámetro de
    señal legítimo y hay aprobadas que lo usan.
    """
    result = validate_code(source)
    if not result.ok:
        raise ValueError("Código inválido:\n  - " + "\n  - ".join(result.problems))

    namespace: dict = {"pd": pd, "np": np, "pandas": pd, "numpy": np}
    exec(compile(source, "<estrategia>", "exec"), namespace)  # noqa: S102 — validado arriba

    space = namespace.get(PARAM_SPACE_NAME)
    problems = _check_param_space(space, exige_stop=exige_stop)

    stop_space = namespace.get(STOP_SPACE_NAME)
    if stop_space is not None:
        problems.extend(_check_stop_space(stop_space))
    elif exige_stop:
        problems.append(
            f"falta {STOP_SPACE_NAME}: en este brazo toda estrategia de un solo "
            f"instrumento debe declarar su distancia de stop (decisions/0117)")

    signals = namespace.get("generate_signals")
    indicators = namespace.get("indicators")

    # Los parámetros declarados deben coincidir con los que aceptan las
    # funciones: si no, el Optimizer sugeriría valores que nadie usa.
    if callable(signals) and isinstance(space, dict):
        import inspect

        posicionales = set(ARG_PAR if es_par else ARG_UN_INSTRUMENTO)
        firma = set(inspect.signature(signals).parameters)

        faltan = posicionales - firma
        if faltan:
            problems.append(
                f"generate_signals debe recibir {', '.join(sorted(posicionales))} "
                f"y le falta {', '.join(sorted(faltan))}"
            )

        accepted = firma - posicionales
        declared = set(space)
        if accepted != declared:
            problems.append(
                f"generate_signals acepta {sorted(accepted)} pero "
                f"{PARAM_SPACE_NAME} declara {sorted(declared)}"
            )

    if problems:
        raise ValueError("Contrato incumplido:\n  - " + "\n  - ".join(problems))

    return StrategyModule(
        param_space=space,
        indicators=indicators,
        generate_signals=signals,
        source=source,
        es_par=es_par,
        stop_space=stop_space,
    )


def smoke_test(module: StrategyModule, ohlcv: pd.DataFrame, params: dict) -> list[str]:
    """Comprueba que la estrategia produce señales utilizables.

    Cero operaciones no es un resultado neutro: significa que la señal es
    imposible —condiciones contradictorias, filtro que nunca se cumple— y el
    repo preview lo documentó como la causa número uno de estrategias muertas.
    """
    problems: list[str] = []
    try:
        entries, exits = module.generate_signals(ohlcv, **params)
    except Exception as exc:  # noqa: BLE001 — cualquier fallo es información
        return [f"generate_signals falló: {type(exc).__name__}: {exc}"]

    for name, serie in (("entradas", entries), ("salidas", exits)):
        if not isinstance(serie, pd.Series):
            problems.append(f"{name}: se esperaba una Serie, llegó {type(serie).__name__}")
        elif len(serie) != len(ohlcv):
            problems.append(f"{name}: {len(serie)} valores para {len(ohlcv)} barras")
        elif serie.dtype != bool:
            problems.append(f"{name}: se esperaban booleanos, el tipo es {serie.dtype}")

    if not problems and not entries.any():
        problems.append("la señal no dispara nunca: revisar si las condiciones se contradicen")

    try:
        ind = module.indicators(ohlcv, **params)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"indicators falló: {type(exc).__name__}: {exc}")
    else:
        if not isinstance(ind, (pd.DataFrame, pd.Series)):
            problems.append(f"indicators: se esperaba DataFrame o Serie, llegó {type(ind).__name__}")
        elif len(ind) != len(ohlcv):
            problems.append(f"indicators: {len(ind)} valores para {len(ohlcv)} barras")

    return problems


def _giros_sin_salida(ent_l, sal_l, ent_c, sal_c) -> int:
    """Cuántas veces se abre la dirección contraria con la otra todavía abierta.

    Una estrategia de par bien formada no gira directo: para pasar de un
    extremo del spread al otro atraviesa la zona neutra, que es donde está su
    salida. Cuando no lo hace, el motor cierra sin abrir y la operación del
    giro desaparece sin dejar rastro (decisions/0048).
    """
    posicion = 0   # +1 largo el spread, -1 corto, 0 fuera
    giros = 0
    for l, sl, c, sc in zip(ent_l, sal_l, ent_c, sal_c):
        if posicion > 0 and c and not sl:
            giros += 1
        elif posicion < 0 and l and not sc:
            giros += 1

        if (posicion > 0 and sl) or (posicion < 0 and sc):
            posicion = 0
        if l:
            posicion = 1
        elif c:
            posicion = -1
    return giros


def smoke_test_par(module: StrategyModule, ohlcv_a: pd.DataFrame,
                   ohlcv_b: pd.DataFrame, params: dict) -> list[str]:
    """Comprueba que una estrategia de par produce señales utilizables.

    Además de lo que exige el caso de un instrumento, verifica que **las
    direcciones no se contradicen**: en una misma barra no puede haber a la vez
    entrada en largo y entrada en corto del spread.

    Se comprueba mecánicamente y no se pide en el prompt porque es exactamente
    el patrón de decisions/0033 y 0039: una instrucción que el contrato no
    verifica acaba incumplida en silencio, y aquí el silencio significaría
    abrir y cerrar la misma posición en la misma barra.
    """
    problems: list[str] = []
    try:
        salida = module.generate_signals(ohlcv_a, ohlcv_b, **params)
    except Exception as exc:  # noqa: BLE001 — cualquier fallo es información
        return [f"generate_signals falló: {type(exc).__name__}: {exc}"]

    if not isinstance(salida, tuple) or len(salida) != 4:
        n = len(salida) if isinstance(salida, tuple) else 1
        return [
            f"generate_signals debe devolver 4 Series "
            f"(entradas_largo, salidas_largo, entradas_corto, salidas_corto) "
            f"y devolvió {n}"
        ]

    NOMBRES = ("entradas_largo", "salidas_largo", "entradas_corto", "salidas_corto")
    for nombre, serie in zip(NOMBRES, salida):
        if not isinstance(serie, pd.Series):
            problems.append(f"{nombre}: se esperaba una Serie, llegó {type(serie).__name__}")
        elif len(serie) != len(ohlcv_a):
            problems.append(f"{nombre}: {len(serie)} valores para {len(ohlcv_a)} barras")
        elif serie.dtype != bool:
            problems.append(f"{nombre}: se esperaban booleanos, el tipo es {serie.dtype}")
    if problems:
        return problems

    ent_l, _, ent_c, _ = salida
    choques = int((ent_l & ent_c).sum())
    if choques:
        problems.append(
            f"en {choques} barras se abre el spread en largo y en corto a la vez: "
            "las dos direcciones son excluyentes"
        )

    giros = _giros_sin_salida(*salida)
    if giros:
        problems.append(
            f"en {giros} barras el spread gira de una dirección a la otra sin "
            "salir antes. Emite la salida de la dirección abierta en la misma "
            "barra o antes de abrir la contraria: un giro directo no se puede "
            "ejecutar y la operación se perdería"
        )

    if not ent_l.any() and not ent_c.any():
        problems.append(
            "la señal no dispara nunca en ninguna dirección: revisar si las "
            "condiciones se contradicen"
        )

    try:
        ind = module.indicators(ohlcv_a, ohlcv_b, **params)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"indicators falló: {type(exc).__name__}: {exc}")
    else:
        if not isinstance(ind, (pd.DataFrame, pd.Series)):
            problems.append(f"indicators: se esperaba DataFrame o Serie, llegó {type(ind).__name__}")
        elif len(ind) != len(ohlcv_a):
            problems.append(f"indicators: {len(ind)} valores para {len(ohlcv_a)} barras")

    return problems


# --- Cobertura de `param_hints` ---------------------------------------------
#
# Fuente: decisions/0145. La idea propone una grilla en `param_hints` y el
# Coder la reescribía a su gusto, a veces disjunta: el optimizador acababa
# buscando en un sitio donde la tesis no decía nada. Se exige COBERTURA y no
# igualdad -- el rango puede ser más ancho -- porque forzar los extremos
# exactos dejaría el óptimo pegado al borde y lo vetaría decisions/0044.
#
# Un escalar no es una grilla: es una constante, y no hay nada que
# PARAM_SPACE tenga que cubrir. `stop_atr` tampoco: el motor lo busca aparte
# (STOP_SPACE, decisions/0117) y PARAM_SPACE nunca lo declara, así que
# exigirle cobertura sería un requisito imposible de cumplir.


def rangos_de_hints(param_hints: dict) -> dict[str, tuple[float, float]]:
    """Normaliza `param_hints` a (mínimo, máximo) por nombre.

    Se aceptan las dos formas numéricas que valen como grilla: una lista o
    tupla de valores, o un diccionario con "min"/"max". Un escalar suelto es
    una constante y se ignora, igual que `stop_atr` (lo busca el optimizador
    aparte) y que todo lo que no sea numérico -- una nota en prosa, una lista
    de etiquetas --: no es una grilla y no hay nada que cubrir.
    """
    def _numero(v) -> bool:
        # Un NaN anularía la comparación (min/max con NaN dependen del
        # orden) y un infinito exigiría un rango imposible: no son grilla.
        return (isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v))

    salida: dict[str, tuple[float, float]] = {}
    for nombre, valor in (param_hints or {}).items():
        if nombre == STOP_PARAM:
            continue
        if isinstance(valor, bool):
            continue  # un bool es un int en Python y no es una grilla
        if isinstance(valor, (int, float)):
            continue  # un escalar es una constante, no un rango a cubrir
        numeros: list[float] = []
        if isinstance(valor, (list, tuple)):
            numeros = [float(v) for v in valor if _numero(v)]
        elif isinstance(valor, dict):
            lo, hi = valor.get("min"), valor.get("max")
            if _numero(lo) and _numero(hi):
                numeros = [float(lo), float(hi)]
        if numeros:
            salida[str(nombre)] = (min(numeros), max(numeros))
    return salida


def param_space_cubre_hints(param_space: dict, param_hints: dict | None) -> list[str]:
    """Problemas de cobertura, en el formato que el Coder reinyecta al modelo.

    Si la idea sugiere más grillas numéricas que parámetros admite el contrato
    (`OPTIMIZER_CONFIG["max_params"]`), la exigencia es imposible de cumplir:
    cubrirlas todas violaría el máximo, y no cubrirlas violaría esto. En ese
    caso no se exige nada y se avisa una vez, en vez de quemar los reintentos
    del Coder en un requisito incumplible.
    """
    problemas: list[str] = []
    if not isinstance(param_space, dict):
        return problemas
    rangos = rangos_de_hints(param_hints or {})
    max_params = OPTIMIZER_CONFIG["max_params"]
    if len(rangos) > max_params:
        log.warning(
            "la idea sugiere %d grillas numéricas y el contrato admite %d "
            "parámetros: no se exige la cobertura de hints (%s)",
            len(rangos), max_params, ", ".join(sorted(rangos)))
        return problemas
    for nombre, (lo_h, hi_h) in rangos.items():
        declarado = param_space.get(nombre)
        if declarado is None:
            problemas.append(
                f"la idea sugiere valores para {nombre!r} y {PARAM_SPACE_NAME} no "
                f"declara ningún parámetro con ese nombre: usa el mismo nombre"
            )
            continue
        lo, hi = float(declarado[0]), float(declarado[1])
        if lo > lo_h or hi < hi_h:
            sugeridos = [lo_h] if lo_h == hi_h else [lo_h, hi_h]
            problemas.append(
                f"el rango de {nombre!r} ({declarado[0]}, {declarado[1]}) no cubre "
                f"los valores sugeridos por la idea {sugeridos}: amplíalo"
            )
    return problemas
