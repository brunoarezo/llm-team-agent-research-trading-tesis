import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_breakout": (40, 80, "int"),
    "m_fast": (10, 60, "int"),
    "m_slow_mult": (2, 5, "int"),
    "n_atr": (7, 30, "int"),
    "atr_mult": (1.5, 4.0, "float"),
}


def indicators(df, n_breakout, m_fast, m_slow_mult, n_atr, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de ruptura calculado solo con barras ya cerradas (excluye la actual)
    rolling_high = high.rolling(n_breakout).max().shift(1)

    # Filtro de dirección de fondo: media rápida vs media lenta (múltiplo entero de m_fast)
    m_slow = m_fast * m_slow_mult
    sma_fast = close.rolling(m_fast).mean()
    sma_slow = close.rolling(m_slow).mean()

    # ATR clásico (Wilder-like con media móvil simple) sobre n_atr barras
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["trend_filter"] = sma_fast - sma_slow
    return out


def generate_signals(df, n_breakout, m_fast, m_slow_mult, n_atr, atr_mult):
    close = df["close"]
    ind = indicators(df, n_breakout, m_fast, m_slow_mult, n_atr, atr_mult)

    rolling_high = ind["rolling_high"]
    trend_ok = ind["trend_filter"] > 0
    atr = ind["atr"]

    breakout = close > rolling_high
    entries = breakout & trend_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    entries_vals = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            # Actualizar máximo alcanzado desde la entrada (incluye la barra actual)
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            current_atr = atr_vals[i]
            if not np.isnan(current_atr):
                stop_level = running_max - atr_mult * current_atr
                if close_vals[i] < stop_level:
                    exits_arr[i] = True
                    in_position = False
                    running_max = -np.inf
                    continue

        if not in_position and entries_vals[i]:
            in_position = True
            running_max = close_vals[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits