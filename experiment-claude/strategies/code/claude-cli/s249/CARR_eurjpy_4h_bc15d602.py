import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (30, 150, "int"),
    "pullback_n": (3, 20, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
    "atr_n": (7, 30, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, ma_slow, pullback_n, pullback_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_slow = close.rolling(ma_slow).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo de los últimos pullback_n cierres, excluyendo la barra actual
    # (usa solo información ya conocida al cierre de la barra anterior).
    rolling_max_close_prev = close.shift(1).rolling(pullback_n).max()

    pullback_threshold = rolling_max_close_prev - pullback_atr * atr

    uptrend = close > sma_slow
    shallow_pullback = (close < pullback_threshold) & uptrend

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["rolling_max_close_prev"] = rolling_max_close_prev
    out["pullback_threshold"] = pullback_threshold
    out["uptrend"] = uptrend.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)

    return out


def generate_signals(df, ma_slow, pullback_n, pullback_atr, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_slow, pullback_n, pullback_atr, atr_n, hold_max)

    entries = ind["shallow_pullback"].astype(bool)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ref_max = np.nan  # máximo de referencia (rolling_max_close_prev) al momento de entrar
    rolling_max_prev_vals = ind["rolling_max_close_prev"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_ref_max = rolling_max_prev_vals[i]
        else:
            bars_held = i - entry_idx
            recovered = (
                not np.isnan(entry_ref_max) and close_vals[i] > entry_ref_max
            )
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ref_max = np.nan

    return entries, exits