import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_mult": (0.05, 1.5, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_max": (2, 20, "int"),
}

# Ventana fija para la mediana de volumen de tics (no es un parámetro libre,
# es un detalle de implementación del filtro de actividad).
_VOL_MEDIAN_WINDOW = 20


def indicators(df, atr_n, gap_mult, close_pos, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # ATR causal: usa solo información hasta la barra previa para fijar el
    # umbral de hueco, de modo que el hueco de la propia barra de entrada
    # no contamine la medida de volatilidad contra la que se compara.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    # Hueco bajista de apertura: positivo cuando la barra abre por debajo
    # del cierre previo.
    gap = prev_close - open_

    # Posición del cierre dentro del rango de su propia barra.
    rng = (high - low).replace(0, np.nan)
    close_range_pos = (close - low) / rng

    # Actividad relativa: volumen de tics frente a la mediana de las
    # últimas _VOL_MEDIAN_WINDOW barras, calculada solo con barras pasadas.
    vol_median = (
        volume.shift(1).rolling(_VOL_MEDIAN_WINDOW, min_periods=_VOL_MEDIAN_WINDOW).median()
    )
    vol_ratio = volume / vol_median

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "gap": gap,
            "close_range_pos": close_range_pos,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, gap_mult, close_pos, vol_mult, hold_max):
    ind = indicators(df, atr_n, gap_mult, close_pos, vol_mult, hold_max)

    # Señal cruda de absorción: hueco bajista de apertura suficientemente
    # grande, cierre recuperado en el tercio superior de su propio rango,
    # y volumen de tics por encima de lo habitual. Las comparaciones con
    # NaN (arranque de las ventanas) se resuelven en False automáticamente.
    raw_entry = (
        (ind["gap"] >= gap_mult * ind["atr_prev"])
        & (ind["close_range_pos"] > close_pos)
        & (ind["vol_ratio"] > vol_mult)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    high_vals = df["high"].to_numpy()
    raw_vals = raw_entry.to_numpy()

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > entry_high or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
        else:
            if raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_held = 0

    return entries, exits