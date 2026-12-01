"""Selección por meseta y calidad del walk-forward.

Fuente: decisions/0006 (gates 3 y 4). El algoritmo de meseta se adapta de
`lib/grid_search.py::seleccionar_por_vecindario` del repo preview; se importa
el método, no ninguno de sus resultados (decisions/0004).

MESETA — POR QUÉ NO EL MEJOR PUNTO
    Quedarse con el máximo de la optimización es la mayor fuente de
    sobreajuste de un pipeline como este: el mejor punto de una malla suele ser
    un artefacto del ruido. Lo que se busca es una **zona estable**, donde los
    parámetros vecinos también funcionen; si al mover un parámetro un paso el
    resultado se derrumba, ese óptimo no va a sobrevivir fuera de muestra.

    El preview lo hacía sobre una malla, mirando vecinos a ±1 paso por
    dimensión. Aquí la optimización es con Optuna (TPE, continuo), así que no
    hay malla: se toman los k ensayos más cercanos en el espacio de parámetros
    normalizado. La idea es la misma; cambia cómo se define "vecino".

R² DE LA CURVA DE EQUITY — QUÉ DETECTA
    Es la implementación operativa del requisito de Kaufman de que las
    ganancias estén repartidas de forma uniforme y no concentradas en un evento
    afortunado. Una curva escalonada (*hockey-stick*) —plana y con un salto
    grande— da un R² bajo aunque el resultado final sea bueno.

    Se calcula sobre la equity acumulada **indexada por operación**, no por
    tiempo: así mide la regularidad del edge y no la del calendario.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Vecinos por defecto para evaluar la meseta.
DEFAULT_K_NEIGHBOURS = 4


@dataclass(frozen=True)
class WalkForwardQuality:
    n_windows: int
    profitable_windows: int
    equity_r2: float
    slope_per_trade: float
    total_trades: int

    @property
    def profitable_fraction(self) -> float:
        return self.profitable_windows / self.n_windows if self.n_windows else 0.0


def _normalize(frame: pd.DataFrame) -> np.ndarray:
    """Escala cada parámetro a [0, 1] para que las distancias sean comparables.

    Sin esto, un parámetro con rango 5-200 dominaría por completo la distancia
    frente a otro con rango 0-1, y los "vecinos" no lo serían.
    """
    values = frame.to_numpy(dtype=float)
    lo, hi = values.min(axis=0), values.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)  # un parámetro constante no aporta distancia
    return (values - lo) / span


def select_by_plateau(
    trials: pd.DataFrame,
    param_cols: list[str],
    metric_col: str,
    floor: float,
    k: int = DEFAULT_K_NEIGHBOURS,
) -> dict | None:
    """Elige los parámetros del centro de la mejor meseta.

    Un ensayo es candidato si **todos** sus k vecinos superan `floor`. Entre los
    candidatos gana el de mayor media de vecindario, no el de mayor valor
    propio. Devuelve `None` si ningún ensayo tiene una meseta válida, que es un
    resultado legítimo: significa que no hay zona robusta y la estrategia no
    debería aprobarse.
    """
    if not param_cols:
        raise ValueError("Hace falta al menos un parámetro para medir vecindad.")
    missing = [c for c in [*param_cols, metric_col] if c not in trials.columns]
    if missing:
        raise ValueError(f"Faltan columnas en los ensayos: {missing}")

    usable = trials.dropna(subset=[*param_cols, metric_col])
    if len(usable) < k + 1:
        return None

    points = _normalize(usable[param_cols])
    metric = usable[metric_col].to_numpy(dtype=float)

    # Distancias entre todos los ensayos; la diagonal se excluye al elegir vecinos.
    dist = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)

    best_score, best_idx = -np.inf, None
    for i in range(len(usable)):
        neighbours = np.argpartition(dist[i], k)[:k]
        if (metric[neighbours] < floor).any() or metric[i] < floor:
            continue
        score = float(np.mean(np.concatenate([metric[neighbours], [metric[i]]])))
        if score > best_score:
            best_score, best_idx = score, i

    if best_idx is None:
        return None
    return usable.iloc[best_idx][param_cols].to_dict()


def plateau_width(
    trials: pd.DataFrame,
    param_cols: list[str],
    metric_col: str,
    floor: float,
) -> float:
    """Fracción de ensayos que superan el piso.

    Es la métrica de robustez que consume el Challenger: una meseta ancha
    significa que el resultado no depende de haber acertado el parámetro.
    """
    usable = trials.dropna(subset=[metric_col])
    if usable.empty:
        return 0.0
    return float((usable[metric_col] >= floor).mean())


def equity_r2(pnl: pd.Series) -> float:
    """R² de la equity acumulada contra una recta, indexada por operación.

    1.0 = ganancia perfectamente regular. Valores bajos delatan una curva
    escalonada, donde el resultado sale de unas pocas operaciones afortunadas.
    """
    if len(pnl) < 3:
        return float("nan")
    equity = np.cumsum(pnl.to_numpy(dtype=float))
    x = np.arange(len(equity), dtype=float)
    var = equity.var()
    if var == 0:
        return float("nan")  # equity constante: la regularidad no está definida
    slope, intercept = np.polyfit(x, equity, 1)
    residual = equity - (slope * x + intercept)
    return float(1 - residual.var() / var)


def slope_per_trade(pnl: pd.Series) -> float:
    """Pendiente de la equity por operación: detecta el desgaste del edge."""
    if len(pnl) < 3:
        return float("nan")
    equity = np.cumsum(pnl.to_numpy(dtype=float))
    return float(np.polyfit(np.arange(len(equity), dtype=float), equity, 1)[0])


def pnl_por_ventana(records: pd.DataFrame, k: int) -> list[pd.Series]:
    """Parte las operaciones en `k` tramos de CALENDARIO iguales.

    Por fecha de salida y no por número de operación: lo que el gate 4 quiere
    saber es si el edge aguanta a lo largo del período, y trocear por cantidad
    de operaciones daría ventanas de duración muy distinta según cuándo la
    estrategia estuvo activa -- justo el efecto que busca detectar.

    Devuelve siempre `k` series, alguna posiblemente vacía: `assess_walk_forward`
    cuenta las rentables sobre el total de ventanas, así que una ventana sin
    operaciones tiene que contar como ventana no rentable y no desaparecer.
    """
    if k < 1:
        raise ValueError(f"Hacen falta al menos 1 ventana, se pidieron {k}.")
    vacia = pd.Series(dtype=float)
    if records is None or not len(records):
        return [vacia.copy() for _ in range(k)]

    orden = records.sort_values("Exit Timestamp")
    t = pd.to_datetime(orden["Exit Timestamp"])
    inicio, fin = t.iloc[0], t.iloc[-1]
    if fin == inicio:
        # Todas cerraron en el mismo instante: no hay calendario que partir.
        return [orden["PnL"].reset_index(drop=True)] + [vacia.copy() for _ in range(k - 1)]

    ventanas: list[pd.Series] = []
    for i in range(k):
        lo = inicio + (fin - inicio) * i / k
        hi = inicio + (fin - inicio) * (i + 1) / k
        # La última incluye su borde derecho; las demás no, para que ninguna
        # operación caiga en dos ventanas.
        dentro = (t >= lo) & (t <= hi) if i == k - 1 else (t >= lo) & (t < hi)
        ventanas.append(orden.loc[dentro.to_numpy(), "PnL"].reset_index(drop=True))
    return ventanas


def assess_walk_forward(window_pnls: list[pd.Series]) -> WalkForwardQuality:
    """Calidad agregada sobre las sub-ventanas del walk-forward.

    Las sub-ventanas se recortan DENTRO del in-sample; reutilizar las ventanas
    de evaluación del experimento sería contaminar el out-of-sample
    (decisions/0006).
    """
    if not window_pnls:
        raise ValueError("Se necesita al menos una sub-ventana.")

    profitable = sum(1 for p in window_pnls if len(p) and p.sum() > 0)
    combined = pd.concat(window_pnls) if window_pnls else pd.Series(dtype=float)

    return WalkForwardQuality(
        n_windows=len(window_pnls),
        profitable_windows=profitable,
        equity_r2=equity_r2(combined),
        slope_per_trade=slope_per_trade(combined),
        total_trades=len(combined),
    )


# --- Partición in-sample / out-of-sample con embargo -------------------------
#
# Fuente: decisions/0018. López de Prado, "Advances in Financial Machine
# Learning" (2018, cap. 7): al partir una serie temporal, las muestras vecinas
# al corte filtran información entre tramos. En nuestro caso concreto, una
# operación abierta antes del corte y cerrada después contamina LOS DOS lados:
# el in-sample "ve" precios posteriores al corte y el out-of-sample hereda una
# posición que no abrió.
#
# El embargo descarta las barras inmediatamente posteriores al corte, de modo
# que ninguna operación pueda solaparse. Su tamaño debe cubrir el horizonte de
# mantenimiento más largo que la estrategia pueda tener.


@dataclass(frozen=True)
class Split:
    in_sample: pd.DataFrame
    out_of_sample: pd.DataFrame
    embargo_bars: int
    cut: pd.Timestamp

    @property
    def embargoed_bars(self) -> int:
        return self.embargo_bars


def split_is_oos(
    ohlcv: pd.DataFrame,
    is_fraction: float,
    embargo_bars: int,
) -> Split:
    """Parte la serie en in-sample y out-of-sample dejando un embargo entre medias.

    El embargo se descuenta del out-of-sample, no del in-sample: el corte
    conserva su posición y lo que se sacrifica son las primeras barras del
    tramo de evaluación, que son las contaminables.
    """
    if not 0 < is_fraction < 1:
        raise ValueError(f"is_fraction debe estar entre 0 y 1, es {is_fraction}.")
    if embargo_bars < 0:
        raise ValueError(f"El embargo no puede ser negativo, es {embargo_bars}.")

    n = len(ohlcv)
    cut_pos = int(n * is_fraction)
    if cut_pos < 1 or cut_pos + embargo_bars >= n:
        raise ValueError(
            f"Serie demasiado corta: {n} barras, corte en {cut_pos}, embargo {embargo_bars}."
        )

    return Split(
        in_sample=ohlcv.iloc[:cut_pos],
        out_of_sample=ohlcv.iloc[cut_pos + embargo_bars:],
        embargo_bars=embargo_bars,
        cut=ohlcv.index[cut_pos],
    )


@dataclass(frozen=True)
class SplitTriple:
    """Los tres tramos del experimento.

    POR QUÉ TRES Y NO DOS
        Con dos tramos, el de evaluación cumple dos papeles incompatibles: ser
        la estimación insesgada del desempeño **y** ser el criterio con el que
        se decide aprobar. Probadas 93 ideas y quedándose con las que salieron
        bien ahí, el desempeño del conjunto aprobado queda sesgado al alza, y
        el Deflated Sharpe no lo corrige: solo cuenta los 25 ensayos del
        optimizador, no las 93 ideas (decisions/0049).

        Separándolos, **validación** decide y **prueba** no se toca hasta el
        final. La cifra que va a la tesis sale de un tramo que nunca participó
        en ninguna selección.

    POR QUÉ 50/25/25
        El tramo de ajuste fija el presupuesto de ensayos vía MinBTL. Con 8
        años de calendario:

            reparto      ajuste  validación  prueba   ensayos
            50/25/25      4,0a      2,0a      2,0a       25
            40/30/30      3,2a      2,4a      2,4a       15
            34/33/33      2,7a      2,7a      2,7a       11

        50/25/25 **no cuesta nada en presupuesto**: mantiene los 4 años que
        justifican los 25 ensayos de decisions/0019. Los otros repartos lo
        recortarían a la mitad, y menos ensayos es peor optimización.

    EL EMBARGO VA EN LAS DOS FRONTERAS
        Una operación abierta que cruce cualquiera de los dos cortes filtraría
        información del tramo siguiente.
    """

    in_sample: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    embargo_bars: int
    cut_validation: pd.Timestamp
    cut_test: pd.Timestamp


def split_tres_tramos(
    ohlcv: pd.DataFrame,
    is_fraction: float = 0.50,
    validation_fraction: float = 0.25,
    embargo_bars: int = 0,
) -> SplitTriple:
    """Parte la serie en ajuste, validación y prueba, con embargo entre tramos.

    El embargo se descuenta del tramo que empieza, no del que termina: los
    cortes conservan su posición y lo que se sacrifica son las primeras barras
    del tramo siguiente, que son las contaminables.
    """
    if not 0 < is_fraction < 1:
        raise ValueError(f"is_fraction debe estar entre 0 y 1, es {is_fraction}.")
    if not 0 < validation_fraction < 1:
        raise ValueError(
            f"validation_fraction debe estar entre 0 y 1, es {validation_fraction}.")
    if is_fraction + validation_fraction >= 1:
        raise ValueError(
            f"No queda tramo de prueba: {is_fraction} + {validation_fraction} >= 1.")
    if embargo_bars < 0:
        raise ValueError(f"El embargo no puede ser negativo, es {embargo_bars}.")

    n = len(ohlcv)
    corte_val = int(n * is_fraction)
    corte_test = int(n * (is_fraction + validation_fraction))

    if corte_val < 1 or corte_test + embargo_bars >= n:
        raise ValueError(
            f"Serie demasiado corta: {n} barras, cortes en {corte_val} y "
            f"{corte_test}, embargo {embargo_bars}."
        )

    return SplitTriple(
        in_sample=ohlcv.iloc[:corte_val],
        validation=ohlcv.iloc[corte_val + embargo_bars:corte_test],
        test=ohlcv.iloc[corte_test + embargo_bars:],
        embargo_bars=embargo_bars,
        cut_validation=ohlcv.index[corte_val],
        cut_test=ohlcv.index[corte_test],
    )
