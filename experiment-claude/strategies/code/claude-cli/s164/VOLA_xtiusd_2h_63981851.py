import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (6, 30, "int"),        # ventana (en barras) del rango de compresión
    "comp_pct": (10.0, 45.0, "float"),  # percentil de la distribución de R (0-100) por debajo del cual hay compresión
    "trail_atr": (1.0, 5.0, "float"),   # multiplicador de ATR(14) para el trailing stop
    "hold_max": (5, 60, "int"),       # número máximo de barras en posición
}


def _atr(high, low, close, period=14):
    """ATR de Wilder, calculado solo con información pasada y presente."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def indicators(df, comp_n, comp_pct, trail_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de compresión R en cada barra t: usa únicamente high/low de las
    # comp_n barras cerradas hasta t inclusive (sin mirar al futuro).
    range_max = high.rolling(comp_n).max()
    range_min = low.rolling(comp_n).min()
    R = range_max - range_min

    # Percentil de la distribución de R en las últimas 250 barras (ventana
    # rolling, solo pasado). comp_pct viene en escala 0-100.
    q = comp_pct / 100.0
    R_threshold = R.rolling(250, min_periods=250).quantile(q)

    compression = (R <= R_threshold).astype(float)

    atr14 = _atr(high, low, close, period=14)

    out = pd.DataFrame(
        {
            "range_max": range_max,
            "range_min": range_min,
            "R": R,
            "R_threshold": R_threshold,
            "compression": compression,
            "atr": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, comp_n, comp_pct, trail_atr, hold_max):
    ind = indicators(df, comp_n, comp_pct, trail_atr, hold_max)

    close = df["close"]
    high = df["high"]

    # Compresión vigente y nivel de ruptura evaluados en la barra ANTERIOR
    # (shift(1)) para no usar información de la barra actual al definir el
    # umbral de ruptura; el disparo lo da el cierre de la barra actual.
    compression_prev = ind["compression"].shift(1).fillna(0).astype(bool)
    breakout_level_prev = ind["range_max"].shift(1)

    raw_entries = compression_prev & (close > breakout_level_prev)
    raw_entries = raw_entries.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    raw_entries_vals = raw_entries.to_numpy()

    n = len(df)
    in_position = False
    bars_held = 0
    max_since_entry = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entries_vals[i]:
                in_position = True
                bars_held = 0
                max_since_entry = high_vals[i]
                entries.iloc[i] = True
        else:
            bars_held += 1
            if high_vals[i] > max_since_entry:
                max_since_entry = high_vals[i]

            atr_i = atr_vals[i]
            if np.isnan(atr_i):
                stop_level = -np.inf
            else:
                stop_level = max_since_entry - trail_atr * atr_i

            if close_vals[i] < stop_level or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                max_since_entry = -np.inf

    return entries, exits