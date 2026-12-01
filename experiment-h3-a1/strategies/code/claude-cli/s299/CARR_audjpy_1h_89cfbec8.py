import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_asia": (0, 8, "int"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (3, 10, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, hora_asia, ma_len, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len).mean()
    ma_ref = ma.shift(ma_len // 2)
    ma_rising = ma > ma_ref
    above_ma = close > ma

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    hour = df.index.hour
    is_session_open = pd.Series(hour == hora_asia, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_ref"] = ma_ref
    out["ma_rising"] = ma_rising.astype(float)
    out["above_ma"] = above_ma.astype(float)
    out["atr14"] = atr14
    out["is_session_open"] = is_session_open.astype(float)
    return out


def generate_signals(df, hora_asia, ma_len, hold_bars, stop_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_asia, ma_len, hold_bars, stop_atr)

    prev_above_ma = ind["above_ma"].shift(1).fillna(0).astype(bool)
    prev_ma_rising = ind["ma_rising"].shift(1).fillna(0).astype(bool)
    is_session_open = ind["is_session_open"].astype(bool)

    regime_ok = prev_above_ma & prev_ma_rising
    entries = is_session_open & regime_ok

    entries = entries.copy()
    exits = pd.Series(False, index=df.index)

    atr14 = ind["atr14"]

    entry_idx_positions = np.where(entries.values)[0]

    in_position = False
    entry_pos = -1
    entry_price = np.nan
    stop_level = np.nan

    entries_final = pd.Series(False, index=df.index)
    exits_final = pd.Series(False, index=df.index)

    for i in range(n):
        if in_position:
            bars_held = i - entry_pos
            hit_stop = close.iloc[i] <= stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits_final.iloc[i] = True
                in_position = False
                entry_pos = -1
                continue

        if not in_position and entries.iloc[i]:
            entries_final.iloc[i] = True
            in_position = True
            entry_pos = i
            entry_price = close.iloc[i]
            atr_val = atr14.iloc[i - 1] if i > 0 else np.nan
            if pd.isna(atr_val):
                atr_val = 0.0
            stop_level = entry_price - stop_atr * atr_val

    return entries_final, exits_final