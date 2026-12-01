"""[4] Optimizer — busca parámetros robustos, no los mejores.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[4], con las
decisiones de 0006 (meseta), 0016 (determinismo) y 0019 (presupuesto de
ensayos).

BÚSQUEDA Y VERIFICACIÓN DE ROBUSTEZ SON DOS PASOS DISTINTOS
    Los ensayos de Optuna **eligen un candidato**; esa es la selección sobre la
    que aplica el presupuesto de MinBTL. Después se evalúan deliberadamente los
    vecinos de ese candidato, en rejilla, solo para **medir** si el entorno
    aguanta.

    El segundo paso no añade grados de libertad a la selección: no se elige el
    mejor de los vecinos, se comprueba si el ya elegido se sostiene. Bailey
    cuenta las configuraciones entre las que se elige el máximo, y aquí no se
    elige entre ellas.

    Separarlos era necesario. Medido sobre una estrategia con edge real, exigir
    la meseta directamente sobre los 25 ensayos dispersos de Optuna rechazaba
    ~37% de los casos por pura suerte de muestreo — falsos negativos, que es la
    tercera crítica de Harvey y Liu al split in-sample/out-of-sample. Con la
    sonda deliberada el veredicto depende de la robustez del candidato y no de
    cuántos ensayos cayeron cerca.

UN ÓPTIMO EN EL BORDE NO ES UNA MESETA
    Si el candidato cae EXACTAMENTE en el mínimo o el máximo de un parámetro, el
    optimizador está chocando contra la pared de la caja: el óptimo verdadero
    puede estar fuera y lo que se mide no es una zona estable. Se rechaza con
    ese motivo explícito, que además le dice al Coder que especificó mal el
    rango.

    Un vecino que se saldría del rango NO se descarta: se evalúa en el límite,
    que es una configuración perfectamente válida. La primera versión marcaba
    borde en cuanto un vecino se salía, y eso convertía el 10% exterior de cada
    parámetro en zona de rechazo automático — con tres parámetros, la mitad de
    las estrategias caía por geometría y no por su calidad (decisions/0028).

    Lo que no se puede hacer es descartar el vecino en silencio: un candidato en
    la esquina parecería tener un vecindario perfecto por no haberlo sondeado.

    Cuando no hay zona robusta, devuelve `None`. Es un resultado legítimo y
    frecuente, no un fallo: significa que la estrategia no debería aprobarse.

VEINTICINCO ENSAYOS, NO CIEN
    El Teorema 2 de Bailey, Borwein, López de Prado y Zhu (2014) da los años de
    historia necesarios para que probar N configuraciones no garantice basura.
    Con nuestros 4,2 años de in-sample el techo son 25 ensayos; 100 requerirían
    6,4 años. Ver decisions/0019.

SEMILLA DERIVADA, NO ALEATORIA
    La semilla sale del identificador de la estrategia y la ventana, así que la
    misma estrategia siempre produce los mismos ensayos. Sin esto, re-correr la
    optimización y quedarse con el resultado favorable sería selección por
    remuestreo — el sesgo que el repo preview documentó al obtener 0,738 en una
    corrida afortunada y 0,666 al re-correrla limpia.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import optuna
import pandas as pd

from team_agent.backtesting.engine import run_backtest, run_pair_backtest
from team_agent.backtesting.walk_forward import (
    DEFAULT_K_NEIGHBOURS,
    plateau_width,
    select_by_plateau,
)
from team_agent.config.gates import PLATEAU_FLOOR
from team_agent.config.settings import OPTIMIZER_CONFIG

# Distancia a la que se sondean los vecinos, como fracción del rango de cada
# parámetro. Un "cambio pequeño" solo tiene sentido relativo a lo explorado.
DEFAULT_PROBE_FRACTION = 0.10

# Cuántos vecinos pueden quedar bajo el piso sin que el entorno se declare
# frágil, y a partir de cuántas sondas se concede esa tolerancia.
#
# Exigir que TODOS pasen es un todo-o-nada sobre estimaciones ruidosas: cada
# vecino es un backtest con su propio error de muestreo. Si un entorno sano
# tiene un 5% de que una sonda caiga bajo cero por azar, pedir que las diez
# pasen deja 0,95^10 = 60% de supervivencia, o sea un 40% de rechazos falsos
# sobre estrategias robustas.
#
# Medido sobre 106 vetos por entorno frágil: el 43% falla por UN SOLO vecino, y
# el caso más repetido es 9 de 10. Es el reparto que cabría esperar del ruido,
# no de fragilidad real (decisions/0071).
#
# Con menos de MIN_SONDAS_PARA_TOLERAR cada sonda pesa demasiado para
# descontarla: en una estrategia de dos parámetros, uno malo de cuatro es la
# cuarta parte de la evidencia.
VECINOS_MALOS_TOLERADOS = 1
MIN_SONDAS_PARA_TOLERAR = 6

METRIC_COL = "metric"

# Nombre del eje binario del brazo `declarado_opcional` (decisions/0119). No es
# una columna de `param_space`/`stop_space`: es la marca de si, EN ESE ENSAYO,
# `stop_atr` se sugirió y aplica. Se registra aparte para no confundirla con
# un parámetro numérico al reconstruir el candidato.
STOP_AXIS_COL = "usa_stop"

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True)
class NeighbourhoodProbe:
    """Resultado de sondear el entorno del candidato."""

    candidate: dict
    metrics: list[float]
    n_ok: int
    # True solo si el óptimo habría sido MEJOR fuera del rango declarado. Estar
    # pegado al límite no basta: el óptimo verdadero puede estar justo ahí
    # (decisions/0044).
    at_boundary: bool
    # Qué parámetros tocan un extremo, mejoren fuera o no. Se registra porque
    # la proporción por equipo dice cómo de bien especifica rangos cada modelo.
    en_el_borde: tuple[str, ...] = ()
    mejoran_fuera: tuple[str, ...] = ()

    @property
    def tolerancia(self) -> int:
        """Vecinos bajo el piso que se admiten sin declarar frágil el entorno."""
        return (VECINOS_MALOS_TOLERADOS
                if len(self.metrics) >= MIN_SONDAS_PARA_TOLERAR else 0)

    @property
    def passed(self) -> bool:
        """El entorno aguanta si casi todos los vecinos superan el piso.

        "Casi" y no "todos" porque cada vecino es una estimación ruidosa y el
        todo-o-nada rechaza estrategias sanas (decisions/0071).
        """
        if not self.metrics or self.at_boundary:
            return False
        return len(self.metrics) - self.n_ok <= self.tolerancia

    @property
    def reason(self) -> str | None:
        if self.passed:
            return None
        if self.at_boundary:
            cuales = ", ".join(self.mejoran_fuera)
            return (
                f"el rango de {cuales} está mal especificado: el óptimo mejora "
                "más allá del límite declarado"
            )
        if not self.metrics:
            return "no se pudo sondear ningún vecino"
        falta = len(self.metrics) - self.n_ok
        return (f"entorno frágil: solo {self.n_ok} de {len(self.metrics)} vecinos "
                f"superan el piso ({falta} bajo el piso, se toleran "
                f"{self.tolerancia})")


@dataclass(frozen=True)
class OptimizerResult:
    best_params: dict | None  # None = el candidato no superó la sonda
    trials: pd.DataFrame  # un ensayo por fila, con sus parámetros y su métrica
    n_trials: int
    plateau_width: float
    seed: int
    probe: NeighbourhoodProbe | None = None
    # La distancia de stop elegida, en múltiplos de ATR. `None` fuera del brazo
    # `declarado` (decisions/0117).
    best_stop_atr: float | None = None
    # Cuantos ensayos llegaron al minimo de operaciones. Separa dos causas
    # opuestas que antes compartian mensaje: una estrategia que no opera lo
    # suficiente sobre ESE instrumento y timeframe es un desajuste corregible
    # al proponer la idea; una que opera y no gana no tiene edge y debe morir.
    # Con el mismo texto para ambas no habia forma de saber cuanto de la
    # perdida era evitable (decisions/0042).
    n_ensayos_con_operaciones: int = 0

    @property
    def found_plateau(self) -> bool:
        return self.best_params is not None

    @property
    def rejection_reason(self) -> str | None:
        if self.found_plateau:
            return None
        if self.probe is None:
            if not self.n_ensayos_con_operaciones:
                return (
                    f"ninguno de los {self.n_trials} ensayos alcanzó el mínimo de "
                    f"{OPTIMIZER_CONFIG['min_trades_insample']} operaciones: la idea "
                    "no opera lo suficiente sobre este instrumento y timeframe"
                )
            return (
                f"ninguna de las {self.n_ensayos_con_operaciones} configuraciones "
                "con operaciones suficientes resultó rentable"
            )
        return self.probe.reason


def derive_seed(strategy_id: str, window: str = "") -> int:
    """Semilla determinista a partir del identificador de la estrategia.

    Se usa un hash estable en lugar de `hash()`, que en Python varía entre
    procesos por la aleatorización de semillas de cadenas.
    """
    digest = hashlib.sha256(f"{strategy_id}|{window}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _suggest(trial: optuna.Trial, param_space: dict) -> dict:
    """Traduce el espacio de búsqueda del Coder a sugerencias de Optuna."""
    params = {}
    for name, spec in param_space.items():
        low, high, kind = spec
        if kind == "int":
            params[name] = trial.suggest_int(name, int(low), int(high))
        elif kind == "float":
            params[name] = trial.suggest_float(name, float(low), float(high))
        else:
            raise ValueError(f"Tipo de parámetro no soportado: {kind!r} en {name!r}.")
    return params


def _restore_types(params: dict, param_space: dict) -> dict:
    """Devuelve cada parámetro con el tipo que declaró el Coder.

    Al pasar por el DataFrame los enteros se vuelven flotantes, y un
    `rolling(5.0)` levanta excepción en pandas. Sin esta restauración, los
    parámetros óptimos romperían la estrategia al aplicarlos.
    """
    return {
        name: int(value) if param_space[name][2] == "int" else float(value)
        for name, value in params.items()
    }


def probe_neighbourhood(
    candidate: dict,
    param_space: dict,
    evaluate: Callable[[dict], float],
    floor: float = PLATEAU_FLOOR,
    fraction: float = DEFAULT_PROBE_FRACTION,
) -> NeighbourhoodProbe:
    """Evalúa los vecinos del candidato para medir si su entorno aguanta.

    Los vecinos son por eje —se mueve un parámetro por vez—, no la rejilla
    completa: con D parámetros son 2·D sondas en lugar de 3^D − 1, que con los
    cinco parámetros permitidos serían 242.

    Un vecino que se saldría del rango se **acota al límite** en lugar de
    descartarse: el límite es una configuración válida y sondearla dice algo.

    QUE EL CANDIDATO ESTÉ EN EL BORDE NO BASTA PARA RECHAZARLO
        Desde dentro del rango, dos situaciones opuestas se ven idénticas: el
        óptimo verdadero está fuera, o el óptimo está justo en el límite. En
        ambas, moverse hacia adentro empeora.

        La única forma de distinguirlas es **mirar hacia fuera**: se evalúa un
        paso más allá del rango declarado y se rechaza solo si allí mejora.

        Medido sobre 13 rechazos por borde, **10 tenían el óptimo genuinamente
        en el límite** y solo 3 mejoraban fuera: el criterio anterior rechazaba
        cuatro veces más de lo debido (decisions/0044).

        Sondear fuera **no es buscar**: nunca se adopta un valor fuera de rango,
        solo se pregunta si allí sería mejor, y la respuesta únicamente puede
        rechazar. Por eso no cuenta como ensayo del optimizador y no entra en el
        Deflated Sharpe, igual que el resto de la sonda (decisions/0020).

        Un valor que no existe —un periodo por debajo de 1— o que hace reventar
        la estrategia significa que no hay nada más allá: es un límite físico y
        el borde es legítimo.
    """
    steps = {
        name: max(1, int(round((hi - lo) * fraction))) if kind == "int" else (hi - lo) * fraction
        for name, (lo, hi, kind) in param_space.items()
    }

    metrics: list[float] = []
    en_el_borde: list[str] = []
    mejoran_fuera: list[str] = []
    base = evaluate(candidate)

    for name, (lo, hi, kind) in param_space.items():
        if candidate[name] <= lo or candidate[name] >= hi:
            en_el_borde.append(name)
            if _mejora_fuera(candidate, name, lo, hi, kind, steps[name], evaluate, base):
                mejoran_fuera.append(name)

        for delta in (-steps[name], steps[name]):
            value = min(max(candidate[name] + delta, lo), hi)
            if value == candidate[name]:
                continue  # acotado sobre el propio candidato: no aporta nada
            neighbour = dict(candidate)
            neighbour[name] = int(value) if kind == "int" else float(value)
            metrics.append(evaluate(neighbour))

    return NeighbourhoodProbe(
        candidate=candidate,
        metrics=metrics,
        n_ok=sum(1 for m in metrics if m >= floor),
        at_boundary=bool(mejoran_fuera),
        en_el_borde=tuple(en_el_borde),
        mejoran_fuera=tuple(mejoran_fuera),
    )


def _mejora_fuera(candidate, name, lo, hi, kind, paso, evaluate, base) -> bool:
    """¿Habría sido mejor un valor más allá del rango declarado?

    Solo se llama con el candidato pegado a un extremo.

    **Qué valor es físicamente válido lo decide la estrategia, no una regla
    nuestra.** Un primer intento descartaba de antemano todo entero menor que 1
    —"no existe un periodo de 0 barras"— y eso impedía sondear fuera en
    cualquier parámetro cuyo mínimo fuera 0 o 1, que son muchos. Se prueba y se
    mira qué pasa: si revienta o si el resultado empeora, no hay nada más allá
    y el borde es un límite legítimo.
    """
    fuera = candidate[name] - paso if candidate[name] <= lo else candidate[name] + paso
    fuera = int(round(fuera)) if kind == "int" else float(fuera)

    prueba = dict(candidate)
    prueba[name] = fuera
    try:
        return evaluate(prueba) > base
    except Exception:  # noqa: BLE001 — que reviente significa que no hay más allá
        return False


def run_optimizer(
    signal_fn: Callable[..., tuple[pd.Series, pd.Series]],
    param_space: dict,
    ohlcv_is: pd.DataFrame,
    symbol: str,
    timeframe: str,
    strategy_id: str,
    n_trials: int | None = None,
    plateau_floor: float = PLATEAU_FLOOR,
    k_neighbours: int = DEFAULT_K_NEIGHBOURS,
    # Segunda pata, para estrategias de par. Con ella, `signal_fn` recibe los
    # dos marcos y devuelve las cuatro series del spread (decisions/0043).
    ohlcv_b: pd.DataFrame | None = None,
    symbol_b: str | None = None,
    # El eje del motor, separado de `param_space`: el stop no llega a
    # `signal_fn` porque no cambia ninguna señal (decisions/0033, 0104, 0116).
    stop_space: dict | None = None,
    # El brazo `declarado_opcional` (decisions/0119): con `True`, cada ensayo
    # elige además SI usar el stop declarado, no solo cuánto. `False` (por
    # defecto) reproduce exactamente el comportamiento de `declarado`: el
    # stop es obligatorio en cuanto se declara `stop_space`.
    stop_opcional: bool = False,
) -> OptimizerResult:
    """Optimiza sobre el in-sample y devuelve el centro de la mejor meseta.

    `signal_fn(ohlcv, **params)` debe devolver la tupla (entradas, salidas).
    Solo ve el in-sample: el out-of-sample no entra aquí en ningún momento.

    `stop_space` agrega un eje más a la búsqueda -- la distancia del stop, en
    múltiplos de ATR -- que se busca y se sondea junto con los parámetros de
    la señal, pero que NUNCA llega a `signal_fn`: se saca de `params` antes de
    llamarla y se le pasa en cambio a `run_backtest`. Los pares quedan fuera
    del brazo (`run_pair_backtest` no acepta stop) aunque se declare
    `stop_space` (decisions/0117).

    UN EJE BINARIO NO ES UN EJE NUMÉRICO (decisions/0119)
        Con `stop_opcional`, cada ensayo primero sugiere `usa_stop` con
        `suggest_categorical` y solo sugiere `stop_atr` si salió `True`; si
        salió `False`, ese ensayo se mide sin stop, tal como si nunca se
        hubiera declarado `stop_space`.

        La sonda de vecindario y el chequeo de borde SOLO se aplican a
        `stop_atr` cuando el candidato ganador lo usó. Si el candidato eligió
        NO usar stop, `stop_atr` se excluye por completo del vecindario que se
        sondea: un `None` no tiene un "paso del 10%" que darle ni un extremo
        contra el que chocar, así que tratarlo como un eje más habría hecho
        que la ausencia de stop disparara el veto de "óptimo en el borde" -- lo
        que el plan de este brazo prohíbe explícitamente. Se sondean, como
        siempre, los ejes de `param_space`; el binario en sí nunca se sondea,
        porque no es un parámetro de la señal ni una distancia: es la elección
        de si el otro eje aplica.
    """
    if not param_space:
        raise ValueError("El espacio de búsqueda está vacío.")
    if (ohlcv_b is None) != (symbol_b is None):
        raise ValueError(
            "Para un par hacen falta `ohlcv_b` y `symbol_b`; para un solo "
            "instrumento, ninguno de los dos."
        )
    if len(param_space) > OPTIMIZER_CONFIG["max_params"]:
        raise ValueError(
            f"{len(param_space)} parámetros libres superan el máximo de "
            f"{OPTIMIZER_CONFIG['max_params']}: la complejidad de un modelo crece "
            f"exponencialmente con sus parámetros (decisions/0019)."
        )

    trials_n = n_trials if n_trials is not None else OPTIMIZER_CONFIG["n_trials"]
    seed = derive_seed(strategy_id)
    rows: list[dict] = []

    es_par = ohlcv_b is not None
    # Los pares quedan fuera del brazo: `run_pair_backtest` no acepta stop, así
    # que declarar `stop_space` sobre una idea de par simplemente no hace nada
    # (decisions/0117).
    #
    # `stop_habilitado`: hay un eje de stop activo en esta corrida (se declaró
    # `stop_space` y no es un par). NO dice si un ensayo concreto lo usó -- eso
    # es `STOP_AXIS_COL`, por ensayo, y solo existe cuando además
    # `stop_opcional` es `True` (decisions/0119).
    stop_habilitado = stop_space is not None and not es_par
    elige_libremente = stop_opcional and stop_habilitado

    # Los dos ejes se buscan juntos, con los mismos 25 ensayos. `n_trials` sale
    # del MinBTL de decisions/0019 como techo de ENSAYOS, no en función del
    # número de dimensiones, así que no se toca -- pero cada eje queda
    # explorado con menos densidad, y eso se declara en el diseño del brazo.
    espacio = {**param_space, **(stop_space if stop_habilitado else {})}

    def _measure(params: dict) -> tuple[float, int]:
        """Backtestea una configuración una sola vez y devuelve métrica y
        operaciones. La comparten la búsqueda y la sonda, para que ambas midan
        exactamente lo mismo.

        `stop_atr` se saca de `params` ANTES de llamar a `signal_fn`: la firma
        de `generate_signals` solo acepta los ejes de `param_space`, y
        pasárselo reventaría con TypeError (decisions/0117). En su lugar viaja
        a `run_backtest`, que es quien lo aplica sobre la posición ya abierta.

        El `pop` va condicionado a `stop_habilitado` porque fuera del brazo
        `stop_atr` NO es un nombre reservado: hay estrategias aprobadas que lo
        declaran como parámetro de señal, y sacárselo a `generate_signals` la
        reventaba con `TypeError: missing 1 required positional argument:
        'stop_atr'`. Si el ensayo eligió no usar stop (`declarado_opcional`),
        la clave simplemente no está en `params` y el `pop` con default
        devuelve `None`: se mide exactamente como si no hubiera `stop_space`.
        """
        params = dict(params)
        stop_atr = params.pop("stop_atr", None) if stop_habilitado else None
        if es_par:
            señales = signal_fn(ohlcv_is, ohlcv_b, **params)
            result = run_pair_backtest(
                ohlcv_is, ohlcv_b, *señales, symbol, symbol_b, timeframe)
        else:
            entries, exits = signal_fn(ohlcv_is, **params)
            result = run_backtest(ohlcv_is, entries, exits, symbol, timeframe,
                                  stop_atr=stop_atr)
        # Una configuración con muy pocas operaciones no es evidencia de nada.
        metric = (
            result.sharpe_ratio
            if result.n_trades >= OPTIMIZER_CONFIG["min_trades_insample"]
            else float("-inf")
        )
        return metric, result.n_trades

    def _evaluate(params: dict) -> float:
        return _measure(params)[0]

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, param_space)
        usa_stop_ensayo = True
        if stop_habilitado:
            # El binario se sugiere APARTE de `_suggest`: no es un rango
            # (low, high, kind) como el resto de `espacio`, es una elección
            # categórica, y solo existe cuando el modo la habilita. En
            # `declarado` (`elige_libremente=False`) no se llama nunca a
            # `suggest_categorical`, así que la secuencia de sugerencias -- y
            # con ella el resultado determinista -- queda idéntica a antes.
            if elige_libremente:
                usa_stop_ensayo = trial.suggest_categorical(
                    STOP_AXIS_COL, [True, False])
            lo, hi, kind = stop_space["stop_atr"]
            params["stop_atr"] = (
                (trial.suggest_int("stop_atr", int(lo), int(hi)) if kind == "int"
                 else trial.suggest_float("stop_atr", float(lo), float(hi)))
                if usa_stop_ensayo else None
            )
        metric, n_trades = _measure(params)
        row = {**params, METRIC_COL: metric, "n_trades": n_trades}
        if stop_habilitado:
            row[STOP_AXIS_COL] = usa_stop_ensayo
        rows.append(row)
        return metric if metric != float("-inf") else -1e9

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    # Sin timeout: un límite de reloj haría que la misma estrategia recibiera
    # menos ensayos en una máquina cargada (decisions/0009).
    study.optimize(objective, n_trials=trials_n)

    trials = pd.DataFrame(rows)
    # `espacio`, no `param_space`: cuando hay stop, los ensayos también
    # registraron `stop_atr` por columna, y hace falta para reconstruir el
    # candidato completo (decisions/0117). `STOP_AXIS_COL` queda AFUERA a
    # propósito: no es un parámetro con rango, es la marca de si `stop_atr`
    # aplica en esa fila.
    param_cols = list(espacio)
    usable = trials[trials[METRIC_COL] != float("-inf")]

    if usable.empty or usable[METRIC_COL].max() < plateau_floor:
        # Ningún ensayo supera el piso: o no opera lo suficiente, o no gana.
        return OptimizerResult(
            best_params=None, trials=trials, n_trials=trials_n, plateau_width=0.0,
            seed=seed, n_ensayos_con_operaciones=len(usable),
        )

    width = plateau_width(usable, param_cols, METRIC_COL, plateau_floor)

    # Los ensayos ELIGEN el candidato; la sonda solo MIDE si aguanta.
    row = usable.loc[usable[METRIC_COL].idxmax()]
    ganador_usa_stop = bool(row[STOP_AXIS_COL]) if stop_habilitado else False

    # QUÉ EJES SE SONDEAN (decisions/0119)
    #
    # Si el candidato ganador SÍ usó stop, `stop_atr` entra a la sonda igual
    # que en `declarado`: se sondean vecinos también en la distancia de stop,
    # y si queda pegado a un extremo de `stop_space` se aplica el mismo
    # chequeo de borde de siempre. Tiene sentido leerlo igual que cualquier
    # otro eje -- "meseta" acá es "el resultado no depende de haber acertado
    # esta distancia exacta" -- y eso vale tanto para el período de una media
    # como para el múltiplo de ATR del stop.
    #
    # Si el candidato ganador NO usó stop, `stop_atr` se saca por completo del
    # vecindario que se sondea, en vez de tratarlo como un eje más con valor
    # `None`. Un `None` no tiene un "paso del 10% del rango" que darle ni un
    # extremo contra el que chocar: sondear sus "vecinos" no mide nada, y
    # dejarlo entrar como si fuera un float convertiría la AUSENCIA de stop en
    # candidata a disparar el veto de "óptimo en el borde" -- justo lo que
    # este brazo no puede hacer. La sonda sigue recorriendo, como siempre, los
    # ejes de `param_space`: lo único que cambia es que el eje del stop no
    # participa cuando no hubo distancia elegida que sondear.
    ejes_candidato = (
        espacio if not stop_habilitado or ganador_usa_stop
        else {k: v for k, v in espacio.items() if k != "stop_atr"}
    )
    candidate = _restore_types(
        {c: row[c] for c in ejes_candidato}, ejes_candidato)
    probe = probe_neighbourhood(candidate, ejes_candidato, _evaluate, plateau_floor)

    best = dict(candidate) if probe.passed else None
    # `best_params` NUNCA puede llevarse `stop_atr`: session.py re-ejecuta la
    # estrategia con `module.generate_signals(**best_params)`, y esa firma
    # solo acepta los ejes de PARAM_SPACE (decisions/0117). Cuando el
    # candidato no usó stop, `stop_atr` ni siquiera está en `candidate` (se
    # excluyó arriba), así que no hay nada que sacarle.
    best_stop_atr = (
        best.pop("stop_atr", None)
        if (best is not None and stop_habilitado and ganador_usa_stop) else None
    )

    return OptimizerResult(
        best_params=best,
        trials=trials,
        n_trials=trials_n,
        plateau_width=width,
        seed=seed,
        probe=probe,
        n_ensayos_con_operaciones=len(usable),
        best_stop_atr=best_stop_atr,
    )
