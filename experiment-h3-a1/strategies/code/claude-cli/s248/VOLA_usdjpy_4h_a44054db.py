import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (10, 60, "int"),
    "q_comp": (0.3, 0.9, "float"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, comp_n, q_comp, atr_n, atr_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Ancho del rango de las ultimas comp_n barras cerradas (incluye la barra actual como ultima cerrada)
    roll_high = high.rolling(comp_n, min_periods=comp_n).max()
    roll_low = low.rolling(comp_n, min_periods=comp_n).min()
    width = roll_high - roll_low

    # Mediana del ancho sobre las ultimas 250 barras (historia larga)
    width_median_250 = width.rolling(250, min_periods=comp_n).median()

    # Compresion activa: ancho actual por debajo del percentil bajo relativo a la mediana
    compression = width < (q_comp * width_median_250)

    # Nivel de ruptura: maximo de la ventana anterior a la barra actual (excluye la barra actual)
    breakout_level = roll_high.shift(1)
    breakdown_level = roll_low.shift(1)

    # ATR para el trailing stop
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["width"] = width
    out["width_median_250"] = width_median_250
    out["compression"] = compression.astype(float)
    out["breakout_level"] = breakout_level
    out["breakdown_level"] = breakdown_level
    out["atr"] = atr
    return out


def generate_signals(df, comp_n, q_comp, atr_n, atr_mult, hold_max):
    ind = indicators(df, comp_n, q_comp, atr_n, atr_mult, hold_max)
    close = df["close"]

    compression = ind["compression"].fillna(0).astype(bool)
    breakout_level = ind["breakout_level"]
    breakdown_level = ind["breakdown_level"]
    atr = ind["atr"]

    # Compresion "activa en la barra previa" -> se evalua con el valor de compression desplazado 1
    compression_prev = compression.shift(1).fillna(False)

    valid = breakout_level.notna() & atr.notna()

    raw_entry = (close > breakout_level) & compression_prev & valid
    entries = raw_entry.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_close = -np.inf
    close_vals = close.values
    breakdown_vals = breakdown_level.values
    atr_vals = atr.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                highest_close = close_vals[i]
        else:
            highest_close = max(highest_close, close_vals[i])

            bd = breakdown_vals[i]
            structural_exit = (not np.isnan(bd)) and (close_vals[i] < bd)

            a = atr_vals[i]
            trailing_exit = (not np.isnan(a)) and (
                close_vals[i] < (highest_close - atr_mult * a)
            )

            time_exit = (i - entry_idx) >= hold_max

            if structural_exit or trailing_exit or time_exit:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                highest_close = -np.inf

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits