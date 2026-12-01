import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 25, "int"),
    "pct_comp": (0.15, 0.45, "float"),
    "lookback_comp": (40, 150, "int"),
    "breakout_n": (10, 40, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, atr_n, pct_comp, lookback_comp, breakout_n, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentil rolling del ATR actual dentro de su propia ventana histórica,
    # usando solo información hasta la barra actual.
    atr_percentile = atr.rolling(lookback_comp, min_periods=lookback_comp).apply(
        lambda w: (w <= w[-1]).sum() / len(w), raw=True
    )

    compression = atr_percentile < pct_comp

    breakout_level = high.rolling(breakout_n, min_periods=breakout_n).max().shift(1)
    exit_ma = close.rolling(breakout_n, min_periods=breakout_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["compression"] = compression
    out["breakout_level"] = breakout_level
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, atr_n, pct_comp, lookback_comp, breakout_n, hold_max):
    ind = indicators(df, atr_n, pct_comp, lookback_comp, breakout_n, hold_max)
    close = df["close"]

    # El régimen "previo" es el de la barra anterior a la ruptura: la
    # compresión debe haberse dado ANTES del cierre que rompe, evitando así
    # usar el ATR/percentil calculado con la propia barra de entrada.
    prior_compression = ind["compression"].shift(1).fillna(False).astype(bool)

    raw_entry = (close > ind["breakout_level"]) & prior_compression
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    ma_vals = ind["exit_ma"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ma = ma_vals[i]
            stop_by_ma = (not np.isnan(ma)) and (close_vals[i] < ma)
            stop_by_time = bars_in_trade >= hold_max
            if stop_by_ma or stop_by_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits