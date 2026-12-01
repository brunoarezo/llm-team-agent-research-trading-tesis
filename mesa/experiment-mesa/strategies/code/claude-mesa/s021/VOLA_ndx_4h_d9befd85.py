import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "e": (1.0, 2.6, "float"),
    "hold": (3, 8, "int"),
    "tp_atr": (0.6, 2.4, "float"),
}

_BROKER_STOP = 2.5
_CLOSE_FRAC = 0.80
_HOURS = (16, 20)


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def indicators(df, e, hold, tp_atr):
    atr_raw = _atr(df, 14)
    atr_prev = atr_raw.shift(1)
    rng = df["high"] - df["low"]
    hour = df.index.hour

    hour_ok = pd.Series(hour, index=df.index).isin(_HOURS)
    range_ratio = rng / atr_prev
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    condition = (
        hour_ok
        & (range_ratio >= e)
        & (close_pos >= _CLOSE_FRAC)
    ).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr_raw
    out["atr_prev"] = atr_prev
    out["range"] = rng
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["hour_ok"] = hour_ok
    out["condition"] = condition
    return out


def generate_signals(df, e, hold, tp_atr):
    n = len(df)
    ind = indicators(df, e, hold, tp_atr)
    condition = ind["condition"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    hour = df.index.hour.to_numpy()

    cond_prev = np.empty(n, dtype=bool)
    cond_prev[0] = False
    cond_prev[1:] = condition[:-1]
    cross = condition & (~cond_prev)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    p0 = np.nan
    a0 = np.nan

    for t in range(n):
        if not in_position:
            if cross[t] and not math.isnan(atr[t]):
                entries[t] = True
                in_position = True
                entry_idx = t
                p0 = close[t]
                a0 = atr[t]
            continue

        bars_held = t - entry_idx
        if bars_held <= 0:
            continue

        hit_tp = close[t] >= p0 + tp_atr * a0
        hit_stop = close[t] <= p0 - _BROKER_STOP * a0
        hit_time = bars_held >= hold

        if hit_tp or hit_stop or hit_time:
            if hour[t] == 0:
                # guarda de medianoche: diferir al cierre de la siguiente barra operable
                continue
            exits[t] = True
            in_position = False
            entry_idx = -1
            p0 = np.nan
            a0 = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s