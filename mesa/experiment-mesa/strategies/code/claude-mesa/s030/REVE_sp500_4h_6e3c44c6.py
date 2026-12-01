import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (2, 6, "int"),
    "b_lo": (0.3, 1.2, "float"),
    "b_hi": (2.0, 5.0, "float"),
    "h": (6, 40, "int"),
    "dec_abandono": (3.0, 6.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, n=24):
    tr = _true_range(df)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _is_operable(df):
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return idx.hour != 0
    return pd.Series(True, index=idx)


def _streak_len(close):
    down = close < close.shift(1)
    streak = pd.Series(0, index=close.index, dtype=float)
    cnt = 0
    vals = down.values
    out = np.zeros(len(close), dtype=float)
    for i in range(len(vals)):
        if i == 0 or not vals[i]:
            cnt = 0
        else:
            cnt += 1
        out[i] = cnt
    return pd.Series(out, index=close.index)


def indicators(df, m, b_lo, b_hi, h, dec_abandono):
    close = df["close"]
    atr = _atr(df, 24)
    streak = _streak_len(close)

    # close previo al inicio de la racha: streak barras hacia atras + 1
    n = len(close)
    close_vals = close.values
    streak_vals = streak.values
    pre_streak_close = np.full(n, np.nan)
    for i in range(n):
        s = int(streak_vals[i])
        idx_pre = i - s - 1
        if idx_pre >= 0:
            pre_streak_close[i] = close_vals[idx_pre]
    pre_streak_close = pd.Series(pre_streak_close, index=close.index)

    dec = (pre_streak_close - close) / atr
    sma20 = close.rolling(20, min_periods=20).mean()
    operable = _is_operable(df)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["streak"] = streak
    out["dec"] = dec
    out["sma20"] = sma20
    out["operable"] = operable
    return out


def generate_signals(df, m, b_lo, b_hi, h, dec_abandono):
    ind = indicators(df, m, b_lo, b_hi, h, dec_abandono)
    close = df["close"]
    n = len(df)
    operable = ind["operable"].values
    streak = ind["streak"].values
    dec = ind["dec"].values
    sma20 = ind["sma20"].values
    close_vals = close.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    bars_held = 0

    # precalculo de la condicion base de entrada (sin filtro de operable/posicion)
    cond_base = (streak >= m) & (~np.isnan(dec)) & (dec >= b_lo) & (dec <= b_hi)

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            can_exit_here = operable[i]
            if can_exit_here:
                exit_cond = False
                if not np.isnan(sma20[i]) and close_vals[i] >= sma20[i]:
                    exit_cond = True
                if not np.isnan(dec[i]) and dec[i] > dec_abandono:
                    exit_cond = True
                if bars_held >= h:
                    exit_cond = True
                if bars_held >= 60:
                    exit_cond = True
                if exit_cond:
                    exits[i] = True
                    in_position = False
                    entry_bar = -1
        else:
            if operable[i] and cond_base[i]:
                entries[i] = True
                in_position = True
                entry_bar = i

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s