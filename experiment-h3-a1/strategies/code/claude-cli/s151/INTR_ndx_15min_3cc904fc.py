import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "hold_bars": (1, 6, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _session_id(df):
    idx = df.index
    return idx.normalize()


def _first_close_of_session(df):
    sess = _session_id(df)
    first_close = df.groupby(sess)["close"].transform("first")
    return first_close


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, hold_bars, atr_n, stop_atr):
    out = pd.DataFrame(index=df.index)

    dow = df.index.dayofweek  # lunes=0 ... viernes=4
    hour = df.index.hour

    out["dow"] = dow
    out["hour"] = hour
    out["is_tue_thu"] = ((dow >= 1) & (dow <= 3)).astype(int)
    out["is_entry_hour"] = (hour == hora_entrada).astype(int)

    first_close = _first_close_of_session(df)
    out["first_close_session"] = first_close
    out["session_return"] = (df["close"] - first_close) / first_close
    out["session_positive"] = (out["session_return"] > 0).astype(int)

    out["atr"] = _atr(df, atr_n)

    out["hold_bars_param"] = hold_bars
    out["stop_atr_param"] = stop_atr

    return out


def generate_signals(df, hora_entrada, hold_bars, atr_n, stop_atr):
    ind = indicators(df, hora_entrada, hold_bars, atr_n, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (
        (ind["is_tue_thu"] == 1)
        & (ind["is_entry_hour"] == 1)
        & (ind["session_positive"] == 1)
        & ind["atr"].notna()
    )
    entries = entry_cond

    entry_price = df["close"].where(entries)
    atr_at_entry = ind["atr"].where(entries)

    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()

    exit_flags = np.zeros(n, dtype=bool)

    for pos in entry_idx_positions:
        target_pos = pos + hold_bars
        e_price = close_vals[pos]
        e_atr = atr_at_entry.iloc[pos]

        stop_price = e_price - stop_atr * e_atr if not math.isnan(e_atr) else -np.inf

        last_pos = min(target_pos, n - 1)

        stop_hit_pos = None
        start_scan = pos + 1
        end_scan = last_pos
        if start_scan <= end_scan:
            for j in range(start_scan, end_scan + 1):
                if low_vals[j] <= stop_price:
                    stop_hit_pos = j
                    break

        if stop_hit_pos is not None:
            exit_flags[stop_hit_pos] = True
        else:
            exit_flags[last_pos] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits