import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "step_pct": (0.005, 0.03, "float"),
    "buf_atr": (0.1, 0.7, "float"),
    "h": (1, 8, "int"),
}


def _session_hour16_close(df):
    hours = df.index.hour
    c_h16 = df["close"].where(hours == 16)
    c_h16_ffill = c_h16.ffill()
    is_h16 = hours == 16
    return c_h16_ffill, is_h16


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def indicators(df, step_pct, buf_atr, h):
    hours = df.index.hour
    is_h16 = hours == 16

    c_h16_ffill, _ = _session_hour16_close(df)
    # c_prev: el cierre de hour=16 de la sesion ANTERIOR (barra h16 previa a la actual)
    c_prev = c_h16_ffill.shift(1).where(is_h16).ffill()
    c_prev = c_prev.where(is_h16)

    step = step_pct * c_prev
    level = np.ceil(c_prev / step) * step
    level = level.where(is_h16)

    atr = _atr(df, 14)
    atr_h16 = atr.where(is_h16).ffill()

    threshold = level + buf_atr * atr_h16
    target = level + step

    out = pd.DataFrame(index=df.index)
    out["c_prev"] = c_prev
    out["level"] = level
    out["step"] = step
    out["atr"] = atr_h16
    out["threshold"] = threshold
    out["target"] = target
    out["is_h16"] = is_h16
    return out


def generate_signals(df, step_pct, buf_atr, h):
    n = len(df)
    hours = df.index.hour
    is_h16 = hours == 16

    ind = indicators(df, step_pct, buf_atr, h)
    level = ind["level"].values
    threshold = ind["threshold"].values
    step = ind["step"].values
    close = df["close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_level = np.nan
    entry_step = np.nan
    bars_held = 0

    for i in range(n):
        if not is_h16[i]:
            continue

        if in_position:
            bars_held += 1
            c = close[i]
            exit_now = False
            if not np.isnan(entry_level) and c < entry_level:
                exit_now = True
            elif not np.isnan(entry_level) and not np.isnan(entry_step) and c >= entry_level + entry_step:
                exit_now = True
            elif bars_held >= h:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_level = np.nan
                entry_step = np.nan
                bars_held = 0
        else:
            L = level[i]
            thr = threshold[i]
            c = close[i]
            if not np.isnan(L) and not np.isnan(thr) and c > thr:
                entries[i] = True
                in_position = True
                entry_level = L
                entry_step = step[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s