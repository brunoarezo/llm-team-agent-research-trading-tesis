import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: continuación del gap de apertura de contado del DAX (gdaxi)
# en la dirección del cierre americano previo.
#
# Tesis: el CFD del DAX cotiza casi 24h pero el contado (Xetra) está cerrado
# entre el cierre europeo y la apertura siguiente. En esa ventana, Wall
# Street reprecia el ciclo global y el CFD solo lo sigue a medias (libro
# fino, sin arbitraje de cesta). En la apertura de Fráncfort aparece el
# flujo mecánico y obligado (creador de mercado de cesta, indexados,
# liquidadores de futuros) que empuja el índice de contado hacia el nuevo
# nivel de referencia global. Se opera solo largo, siguiendo huecos alcistas
# que no se están rellenando, en régimen alcista, y se sale en pocas horas.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "open_h": (5, 10, "int"),      # hora UTC de la barra de apertura europea (Xetra abre ~07-08 UTC)
    "gap_mult": (0.1, 2.0, "float"),  # umbral del hueco nocturno en múltiplos de ATR horario
    "atr_n": (10, 50, "int"),      # nº de barras 1h para el ATR de referencia de volatilidad
    "trend_n": (20, 150, "int"),   # nº de barras 1h para el filtro de régimen (SMA)
    "hold_max": (1, 16, "int"),    # nº de barras tras la entrada hasta la salida temporal
}


def _ref_close_series(df, day_index):
    """Cierre de la última barra de la sesión (calendario) anterior,
    propagado a todas las barras del día en curso. No usa información
    futura: se calcula sobre días ya cerrados en su totalidad y se
    proyecta hacia adelante sobre el día siguiente."""
    daily_last_close = df["close"].groupby(day_index).last()
    daily_last_close_prev = daily_last_close.shift(1)
    ref_close = day_index.map(daily_last_close_prev)
    return ref_close


def indicators(df, open_h, gap_mult, atr_n, trend_n, hold_max):
    day_index = pd.Series(df.index.normalize(), index=df.index)

    # Nivel de referencia: cierre de la última barra de la sesión previa.
    ref_close = _ref_close_series(df, day_index)

    # ATR horario "hasta el cierre previo": excluye la propia barra de
    # apertura para no mezclar el rango que se está formando con el filtro
    # de volatilidad usado para calibrar la magnitud del hueco.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    # Hueco nocturno: cierre actual frente al cierre de la sesión previa.
    gap = df["close"] - ref_close

    # Posición del cierre dentro del rango propio de la barra (confirmación
    # de que el hueco no se está rellenando).
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    upper_ratio = ((df["close"] - df["low"]) / bar_range).fillna(0.0)

    # Filtro de régimen.
    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()

    is_open_bar = (df.index.hour == open_h).astype(float)

    out = pd.DataFrame(
        {
            "ref_close": ref_close.values,
            "gap": gap.values,
            "atr": atr.values,
            "upper_ratio": upper_ratio.values,
            "sma_trend": sma_trend.values,
            "is_open_bar": is_open_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, open_h, gap_mult, atr_n, trend_n, hold_max):
    ind = indicators(df, open_h, gap_mult, atr_n, trend_n, hold_max)

    hour = df.index.hour
    is_open = hour == open_h

    gap_ok = ind["gap"] >= (gap_mult * ind["atr"])
    upper_ok = ind["upper_ratio"] >= (2.0 / 3.0)
    regime_ok = df["close"] > ind["sma_trend"]

    entries_bool = is_open & gap_ok.to_numpy() & upper_ok.to_numpy() & regime_ok.to_numpy()
    entries = pd.Series(entries_bool, index=df.index).fillna(False)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    # Salida temporal: hold_max barras después de la entrada.
    exit_time = np.zeros(n, dtype=bool)
    target_positions = entry_positions + hold_max
    valid = target_positions < n
    exit_time[target_positions[valid]] = True

    # Stop: el hueco se ha rellenado por completo (ruido nocturno, no ajuste
    # de cesta pendiente).
    stop_ok = (df["close"] < ind["ref_close"]).fillna(False).to_numpy()

    exits = pd.Series(exit_time | stop_ok, index=df.index)

    return entries, exits