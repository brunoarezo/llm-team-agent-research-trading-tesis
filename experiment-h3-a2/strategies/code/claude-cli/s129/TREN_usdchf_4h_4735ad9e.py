import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (20, 80, "int"),
    "ma_slow": (100, 300, "int"),
    "atr_n": (7, 30, "int"),
    "stop_atr": (2.0, 6.0, "float"),
}


def indicators(df, ma_fast, ma_slow, atr_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["atr"] = atr
    out["ma_diff"] = fast_ma - slow_ma
    out["close_vs_fast"] = close - fast_ma
    return out


def generate_signals(df, ma_fast, ma_slow, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, ma_fast, ma_slow, atr_n, stop_atr)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    atr = ind["atr"]

    fast_above_slow = fast_ma > slow_ma
    fast_above_slow_prev = fast_above_slow.shift(1).fillna(False)

    close_above_fast = close > fast_ma

    valid = fast_ma.notna() & slow_ma.notna() & atr.notna()

    # Entrada: la media rápida está por encima de la lenta (cruce ya
    # confirmado y sostenido, sin usar información futura) y el cierre
    # está por encima de la media rápida.
    entries = fast_above_slow & fast_above_slow_prev & close_above_fast & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_below_fast = (close < fast_ma).fillna(False)
    fast_cross_below_slow = (~fast_above_slow & fast_above_slow_prev).fillna(False)

    in_position = False
    running_max = np.nan
    close_vals = close.values
    atr_vals = atr.values
    close_below_fast_vals = close_below_fast.values
    fast_cross_below_slow_vals = fast_cross_below_slow.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if not np.isnan(close_vals[i]):
                running_max = max(running_max, close_vals[i])

            vol_stop_hit = False
            if not np.isnan(atr_vals[i]) and not np.isnan(running_max):
                vol_stop_hit = close_vals[i] < (running_max - stop_atr * atr_vals[i])

            if close_below_fast_vals[i] or fast_cross_below_slow_vals[i] or vol_stop_hit:
                exits_vals[i] = True
                in_position = False
                running_max = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                running_max = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits