import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 60, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "ma_n": (10, 80, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, exp_mult, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low) / close
    rng_avg = rng.rolling(atr_n, min_periods=atr_n).mean()

    midpoint = low + 0.5 * (high - low)
    close_above_mid = close > midpoint

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    close_above_ma = close > ma

    expansion_ratio = rng / rng_avg

    out = pd.DataFrame(index=df.index)
    out["range_pct"] = rng
    out["range_avg"] = rng_avg
    out["expansion_ratio"] = expansion_ratio
    out["midpoint"] = midpoint
    out["close_above_mid"] = close_above_mid
    out["ma"] = ma
    out["close_above_ma"] = close_above_ma

    return out


def generate_signals(df, atr_n, exp_mult, ma_n, hold_bars):
    ind = indicators(df, atr_n, exp_mult, ma_n, hold_bars)

    expansion_ok = ind["expansion_ratio"] > exp_mult
    closed_upper_half = ind["close_above_mid"]
    trend_ok = ind["close_above_ma"]

    signal_bar = expansion_ok & closed_upper_half & trend_ok
    # La señal se calcula con la barra ya cerrada; se ejecuta en la apertura
    # de la barra siguiente, por lo que se desplaza un periodo hacia adelante
    # (esto usa solo información pasada, no futura).
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    below_ma_exit = ~ind["close_above_ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    below_ma_arr = below_ma_exit.to_numpy()

    in_position = False
    position_exit_idx = -1

    for i in range(n):
        if in_position:
            if i >= position_exit_idx or below_ma_arr[i]:
                exits.iloc[i] = True
                in_position = False
                continue

        if entries.iloc[i] and not in_position:
            in_position = True
            position_exit_idx = i + hold_bars

    return entries, exits