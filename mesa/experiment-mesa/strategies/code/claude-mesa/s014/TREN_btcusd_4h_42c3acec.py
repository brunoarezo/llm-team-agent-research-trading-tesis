import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_imp": (20, 150, "int"),
    "a_lo": (0.5, 3.0, "float"),
    "a_band": (1.0, 6.0, "float"),
}


def indicators(df, w_imp, a_lo, a_band):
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

    atr = tr.rolling(window=50, min_periods=50).mean().shift(1)

    hc = close.rolling(window=w_imp, min_periods=w_imp).max().shift(1)

    dd = (hc - close) / atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["hc"] = hc
    out["dd"] = dd
    return out


def generate_signals(df, w_imp, a_lo, a_band):
    ind = indicators(df, w_imp, a_lo, a_band)
    dd = ind["dd"]
    hc = ind["hc"]
    atr = ind["atr"]
    close = df["close"]

    not_midnight = df.index.hour != 0

    valid = dd.notna() & hc.notna() & atr.notna()

    entry_cond = valid & (dd >= a_lo) & (dd <= a_lo + a_band) & not_midnight

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    hc_vals = hc.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values
    hours = df.index.hour

    in_position = False
    hc_e = np.nan
    atr_e = np.nan
    p_e = np.nan
    bars_held = 0
    pending_exit = False

    for i in range(n):
        if in_position:
            bars_held += 1

            exit_signal = False
            if close_vals[i] >= hc_e:
                exit_signal = True
            elif close_vals[i] <= p_e - 2.5 * atr_e:
                exit_signal = True
            elif bars_held >= 30:
                exit_signal = True

            if pending_exit:
                exits[i] = True
                in_position = False
                pending_exit = False
                bars_held = 0
                hc_e = np.nan
                atr_e = np.nan
                p_e = np.nan
                continue

            if exit_signal:
                if hours[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
                    hc_e = np.nan
                    atr_e = np.nan
                    p_e = np.nan
        else:
            if entry_cond_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                hc_e = hc_vals[i]
                atr_e = atr_vals[i]
                p_e = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits