import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "compresion_pct": (10.0, 50.0, "float"),
    "k_atr": (1.5, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_donchian, atr_n, compresion_pct, k_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    # Máximo de las n_donchian barras ANTERIORES (excluye la barra actual)
    donchian_max = high.rolling(n_donchian).max().shift(1)

    # ATR de la barra previa a la potencial ruptura
    atr_lag = atr.shift(1)

    # Percentil compresion_pct del ATR de las últimas 200 barras (todas ellas
    # previas a la barra actual, por eso se calcula sobre atr_lag)
    compression_threshold = atr_lag.rolling(200, min_periods=50).quantile(
        compresion_pct / 100.0
    )

    out = pd.DataFrame(
        {
            "atr": atr,
            "donchian_max": donchian_max,
            "atr_lag": atr_lag,
            "compression_threshold": compression_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_donchian, atr_n, compresion_pct, k_atr, hold_max):
    ind = indicators(df, n_donchian, atr_n, compresion_pct, k_atr, hold_max)

    atr = ind["atr"]
    donchian_max = ind["donchian_max"]
    atr_lag = ind["atr_lag"]
    compression_threshold = ind["compression_threshold"]

    close = df["close"]
    high = df["high"]

    breakout = close > donchian_max
    compression_ok = atr_lag < compression_threshold
    raw_entry = (
        breakout
        & compression_ok
        & donchian_max.notna()
        & atr_lag.notna()
        & compression_threshold.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    high_vals = high.values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_bar = -1
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            if high_vals[i] > highest_since_entry:
                highest_since_entry = high_vals[i]

            bars_held = i - entry_bar
            current_atr = atr_vals[i]
            if not np.isnan(current_atr):
                stop_price = highest_since_entry - k_atr * current_atr
            else:
                stop_price = -np.inf

            time_exit = bars_held >= hold_max
            stop_exit = close_vals[i] <= stop_price

            if time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_bar = -1
                highest_since_entry = -np.inf
                continue

        if not in_position and raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar = i
            highest_since_entry = high_vals[i]

    return entries, exits