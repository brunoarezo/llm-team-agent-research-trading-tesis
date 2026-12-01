import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (6, 14, "int"),
    "a": (0.8, 1.4, "float"),
    "hold_mult": (3, 8, "int"),
}


def indicators(df, k, a, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    L_k = low.rolling(k).min()
    U_k = high.rolling(k).max()
    R_k = U_k - L_k

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # ATR conocido SOLO con datos cerrados hasta t-k
    atr_shifted = atr.shift(k)

    move_up = close - L_k
    threshold = a * atr_shifted * math.sqrt(k)
    close_in_top = close >= (L_k + 0.8 * R_k)

    cond = (move_up >= threshold) & close_in_top

    out = pd.DataFrame(index=df.index)
    out["L_k"] = L_k
    out["U_k"] = U_k
    out["R_k"] = R_k
    out["atr_shifted"] = atr_shifted
    out["move_up"] = move_up
    out["threshold"] = threshold
    out["cond"] = cond.astype(float)
    out["atr14"] = atr

    return out


def generate_signals(df, k, a, hold_mult):
    n = len(df)
    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(0).astype(bool)
    atr14 = ind["atr14"]

    close = df["close"]
    low = df["low"]
    index = df.index

    is_midnight = pd.Series(False, index=index)
    try:
        hours = pd.DatetimeIndex(index).hour
        is_midnight = pd.Series(hours == 0, index=index)
    except Exception:
        pass

    cond_prev = cond.shift(1).fillna(False)
    raw_cross = (~cond_prev) & cond

    entries = pd.Series(False, index=index)
    exits = pd.Series(False, index=index)

    in_position = False
    entry_idx = None
    P0 = None
    A0 = None
    hold_bars = None
    pending_exit = False

    for i in range(n):
        if not in_position:
            if raw_cross.iloc[i] and not is_midnight.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                P0 = close.iloc[i]
                a0_val = atr14.iloc[i]
                A0 = a0_val if pd.notna(a0_val) else 0.0
                hold_bars = round(hold_mult * k)
                pending_exit = False
        else:
            stop_hit = low.iloc[i] <= (P0 - 2.5 * A0)
            time_hit = (i - entry_idx) >= hold_bars
            should_exit = stop_hit or time_hit or pending_exit

            if should_exit:
                if is_midnight.iloc[i]:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = None
                    P0 = None
                    A0 = None
                    hold_bars = None
                    pending_exit = False

    return entries, exits