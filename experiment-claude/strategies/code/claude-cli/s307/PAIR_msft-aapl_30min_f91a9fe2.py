import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 80, "int"),
    "atr_n": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "exit_frac": (0.1, 0.9, "float"),
    "hold_max": (4, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df_a, df_b, ma_n, atr_n, k, exit_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = close_a / close_b
    r_ma = r.rolling(ma_n, min_periods=ma_n).mean()

    atr_a = _atr(df_a, atr_n)
    atr_b = _atr(df_b, atr_n)
    s = (atr_a / close_a) + (atr_b / close_b)

    rel_dev = (r / r_ma) - 1.0

    is_first_bar = pd.Series(False, index=r.index)
    session_day = r.index.normalize()
    is_first_bar.iloc[1:] = session_day[1:] != session_day[:-1]
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = True

    out = pd.DataFrame({
        "r": r,
        "r_ma": r_ma,
        "atr_a": atr_a,
        "atr_b": atr_b,
        "s": s,
        "rel_dev": rel_dev,
        "is_first_bar": is_first_bar,
    })
    return out


def generate_signals(df_a, df_b, ma_n, atr_n, k, exit_frac, hold_max):
    ind = indicators(df_a, df_b, ma_n, atr_n, k, exit_frac, hold_max)
    rel_dev = ind["rel_dev"]
    s = ind["s"]
    is_first_bar = ind["is_first_bar"]

    valid = rel_dev.notna() & s.notna() & (s > 0)

    lower_band = -k * s
    upper_band = k * s
    exit_band = exit_frac * k * s

    long_entry_raw = valid & (~is_first_bar) & (rel_dev < lower_band)
    short_entry_raw = valid & (~is_first_bar) & (rel_dev > upper_band)

    exit_signal_raw = valid & (rel_dev.abs() < exit_band)

    session_day = df_a.index.to_series().dt.normalize()
    session_day.index = df_a.index
    next_day = session_day.shift(-1)
    is_session_last_bar = pd.Series(False, index=df_a.index)
    is_session_last_bar.iloc[:-1] = session_day.iloc[:-1].values != next_day.iloc[:-1].values
    if len(is_session_last_bar) > 0:
        is_session_last_bar.iloc[-1] = True

    n = len(rel_dev)
    idx = rel_dev.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    long_raw = long_entry_raw.values
    short_raw = short_entry_raw.values
    exit_raw = exit_signal_raw.values
    last_bar_flags = is_session_last_bar.values
    valid_arr = valid.values

    for i in range(n):
        if position == 0:
            can_long = bool(long_raw[i]) and valid_arr[i]
            can_short = bool(short_raw[i]) and valid_arr[i]
            if can_long and not can_short:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif can_short and not can_long:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
            # if both true simultaneously (shouldn't happen given band signs), skip to stay safe
        else:
            bars_held += 1
            should_exit = False
            if valid_arr[i] and bool(exit_raw[i]):
                should_exit = True
            if bars_held >= hold_max:
                should_exit = True
            if bool(last_bar_flags[i]):
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short