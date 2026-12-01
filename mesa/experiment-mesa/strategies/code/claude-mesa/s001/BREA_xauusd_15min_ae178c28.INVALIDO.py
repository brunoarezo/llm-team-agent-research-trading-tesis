import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_mult": (3.0, 8.0, "float"),
    "trail_atr": (5.0, 20.0, "float"),
    "atr_len": (20, 150, "int"),
}


def _atr(df, atr_len):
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
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, comp_mult, trail_atr, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_window = 96

    # atr[t] usa datos cerrados hasta t-1 inclusive: se calcula sobre el close
    # anterior y se desplaza una barra.
    atr = _atr(df, atr_len).shift(1)

    # hh/ll[t]: maximo/minimo de las 96 barras previas a t (sin incluir t)
    hh = high.shift(1).rolling(window=range_window, min_periods=range_window).max()
    ll = low.shift(1).rolling(window=range_window, min_periods=range_window).min()

    range_width = hh - ll
    comp_threshold = comp_mult * atr

    out = pd.DataFrame(index=df.index)
    out["hh"] = hh
    out["ll"] = ll
    out["atr"] = atr
    out["range_width"] = range_width
    out["comp_threshold"] = comp_threshold
    out["breakout_level"] = hh
    out["stop_distance"] = trail_atr * atr
    return out


def generate_signals(df, comp_mult, trail_atr, atr_len):
    close = df["close"]
    ind = indicators(df, comp_mult, trail_atr, atr_len)

    hh = ind["hh"]
    atr = ind["atr"]
    range_width = ind["range_width"]
    comp_threshold = ind["comp_threshold"]

    valid = hh.notna() & atr.notna()

    breakout = close > hh
    compressed = range_width <= comp_threshold

    raw_entry = valid & breakout & compressed

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    max_close = np.nan

    for t in range(n):
        if in_position:
            if close_vals[t] > max_close or np.isnan(max_close):
                max_close = close_vals[t]
            stop_atr = atr_vals[t]
            if not np.isnan(stop_atr) and not np.isnan(max_close):
                stop_level = max_close - trail_atr * stop_atr
                if close_vals[t] <= stop_level:
                    exits[t] = True
                    in_position = False
                    max_close = np.nan
        else:
            if raw_entry_vals[t]:
                entries[t] = True
                in_position = True
                max_close = close_vals[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits