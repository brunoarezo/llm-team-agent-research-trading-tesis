import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "k_us": (0.0, 1.5, "float"),
    "k_tk_lo": (-1.0, 1.0, "float"),
    "hold_bars": (2, 8, "int"),
}

_ATR_LEN = 20
_TK_ABS_LIMIT = 2.5
_STOP_ATR_MULT = 1.0
_SQRT2 = math.sqrt(2.0)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k_us, k_tk_lo, hold_bars):
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    # ATR(20) causal: only uses the current (already closed) bar and past bars.
    tr = _true_range(df)
    atr = tr.rolling(_ATR_LEN, min_periods=_ATR_LEN).mean()
    atrpct = atr / close.replace(0.0, np.nan)

    # Fixed 4h schedule (00,04,08,12,16,20): hour08 is 1 bar after hour04(same day),
    # 3 bars after hour20(prev day), 5 bars after hour12(prev day). shift() only
    # ever looks backward, so this never touches future bars.
    c_h04_same_day = close.shift(1)
    c_h20_prev = close.shift(3)
    c_h12_prev = close.shift(5)

    mask_h08 = hour == 8

    denom = atrpct * _SQRT2
    with np.errstate(divide="ignore", invalid="ignore"):
        t_raw = np.log(c_h04_same_day / c_h20_prev) / denom
        u_raw = np.log(c_h20_prev / c_h12_prev) / denom

    t = pd.Series(np.where(mask_h08, t_raw, np.nan), index=df.index)
    u = pd.Series(np.where(mask_h08, u_raw, np.nan), index=df.index)

    entry_cond = (
        mask_h08
        & (u >= k_us)
        & (t <= k_tk_lo)
        & (t.abs() <= _TK_ABS_LIMIT)
    ).fillna(False)

    # Frozen Tokyo spot close (hour04 of current day), carried forward causally
    # (ffill only propagates already-known past values, never future ones).
    c04_only = close.where(hour == 4)
    frozen_c04 = c04_only.ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atrpct"] = atrpct
    out["u"] = u
    out["t"] = t
    out["frozen_c04"] = frozen_c04
    out["entry_cond"] = entry_cond.astype(float)
    return out


def generate_signals(df, k_us, k_tk_lo, hold_bars):
    ind = indicators(df, k_us, k_tk_lo, hold_bars)
    n = len(df)

    close = df["close"].values
    atr = ind["atr"].values
    frozen_c04 = ind["frozen_c04"].values
    hour = df.index.hour.values

    # Signal is evaluated at the close of the hour08 bar; execution happens at
    # the NEXT bar's open (always the hour12 bar on this fixed schedule).
    entry_cond = ind["entry_cond"].values.astype(bool)
    exec_candidate = np.zeros(n, dtype=bool)
    if n > 1:
        exec_candidate[1:] = entry_cond[:-1]
    # Safety postponement in case the following bar is ever the hour00 bar.
    for i in range(1, n):
        if entry_cond[i - 1] and hour[i] == 0 and i + 1 < n:
            exec_candidate[i] = False
            exec_candidate[i + 1] = True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    frozen_level = np.nan
    time_exit_i = -1

    i = 0
    while i < n:
        if not in_pos:
            if exec_candidate[i]:
                entries[i] = True
                in_pos = True
                frozen_level = frozen_c04[i]
                tgt = i + hold_bars
                if tgt < n and hour[tgt] == 0:
                    tgt += 1
                time_exit_i = tgt
            i += 1
            continue

        # Position open: check which exit path fires first, in time order.
        if i >= time_exit_i:
            if time_exit_i < n:
                exits[time_exit_i] = True
            in_pos = False
            frozen_level = np.nan
            i = max(i, time_exit_i) + 1 if time_exit_i >= i else i + 1
            continue

        stop_trigger = (not np.isnan(frozen_level)) and (
            close[i] < (frozen_level - _STOP_ATR_MULT * atr[i])
        )
        if stop_trigger:
            exit_i = i + 1
            if exit_i < n and hour[exit_i] == 0:
                exit_i += 1
            if exit_i < n:
                exits[exit_i] = True
            in_pos = False
            frozen_level = np.nan
            i = exit_i + 1 if exit_i < n else n
            continue

        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s