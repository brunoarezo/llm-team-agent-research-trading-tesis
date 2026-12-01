import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_n": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (1.2, 3.0, "float"),
    "pos_thresh": (0.5, 0.85, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()
    return atr


def indicators(df, ema_n, atr_n, k_atr, pos_thresh, hold_max):
    ema = df["close"].ewm(span=ema_n, adjust=False, min_periods=ema_n).mean()
    atr = _atr(df, atr_n)

    lower_band = ema - k_atr * atr
    upper_band = ema + k_atr * atr
    stop_band = ema - 2.0 * k_atr * atr

    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_pos_in_bar = (df["close"] - df["low"]) / bar_range
    close_pos_in_bar = close_pos_in_bar.fillna(0.5)

    below_lower = df["close"] < lower_band
    exhaustion = close_pos_in_bar > pos_thresh

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["upper_band"] = upper_band
    out["stop_band"] = stop_band
    out["close_pos_in_bar"] = close_pos_in_bar
    out["below_lower"] = below_lower.astype(float)
    out["exhaustion"] = exhaustion.astype(float)

    return out


def generate_signals(df, ema_n, atr_n, k_atr, pos_thresh, hold_max):
    ind = indicators(df, ema_n, atr_n, k_atr, pos_thresh, hold_max)

    raw_entry = (df["close"] < ind["lower_band"]) & (ind["close_pos_in_bar"] > pos_thresh)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close = df["close"].values
    ema = ind["ema"].values
    stop_band = ind["stop_band"].values
    raw_entry_vals = raw_entry.values
    valid = ~(np.isnan(ema) | np.isnan(stop_band))

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if valid[i] and raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            back_above_ema = close[i] > ema[i]
            stop_hit = close[i] < stop_band[i]
            time_exit = bars_in_trade >= hold_max

            if back_above_ema or stop_hit or time_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits