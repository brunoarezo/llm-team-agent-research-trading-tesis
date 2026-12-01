import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_bars": (2, 10, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "hold_max": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 28, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()
    return atr


def indicators(df, m_bars, k_atr, hold_max, stop_atr, atr_period):
    atr = _atr(df, atr_period)

    close_shift_m = df["close"].shift(m_bars)
    caida = (close_shift_m - df["close"]) / atr

    rng = df["high"] - df["low"]
    upper_third_level = df["low"] + (2.0 / 3.0) * rng
    bullish_bar = df["close"] > df["open"]
    upper_third_bar = df["close"] >= upper_third_level
    exhaustion = bullish_bar | upper_third_bar

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_atr"] = caida
    out["exhaustion_signal"] = exhaustion.astype(float)
    out["close_shift_m"] = close_shift_m
    out["upper_third_level"] = upper_third_level

    return out


def generate_signals(df, m_bars, k_atr, hold_max, stop_atr, atr_period):
    ind = indicators(df, m_bars, k_atr, hold_max, stop_atr, atr_period)

    atr = ind["atr"]
    caida = ind["caida_atr"]
    exhaustion = ind["exhaustion_signal"] > 0.5
    close_shift_m = ind["close_shift_m"]

    valid = atr.notna() & caida.notna()

    entries = valid & (caida > k_atr) & exhaustion

    n = len(df)
    close = df["close"].values
    low = df["low"].values
    atr_vals = atr.values
    close_shift_m_vals = close_shift_m.values
    entries_vals = entries.values

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_low = np.nan
    target = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target)) and close[i] >= target
            hit_stop = (not np.isnan(stop_level)) and close[i] <= stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                entry_low = np.nan
                target = np.nan
                stop_level = np.nan
                continue

        if (not in_pos) and entries_vals[i] and not np.isnan(atr_vals[i]):
            in_pos = True
            entry_idx = i
            entry_low = low[i]
            target = close_shift_m_vals[i]
            stop_level = entry_low - stop_atr * atr_vals[i]

    entries_out = pd.Series(entries_vals, index=df.index)
    exits_out = pd.Series(exits, index=df.index)

    return entries_out, exits_out