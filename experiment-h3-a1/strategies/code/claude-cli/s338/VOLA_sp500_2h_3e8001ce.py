import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "exp_mult": (0.8, 2.5, "float"),
    "ma_len": (10, 60, "int"),
    "exit_look": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, atr_len, exp_mult, ma_len, exit_look, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_len)
    bar_range = high - low

    bearish = close < open_
    expansion = bar_range > (exp_mult * atr)
    bearish_expansion = bearish & expansion

    prev1_bear_exp = bearish_expansion.shift(1)
    prev2_bear_exp = bearish_expansion.shift(2)

    # posición del cierre dentro del rango de la barra actual (0=low,1=high)
    range_safe = bar_range.replace(0, np.nan)
    close_pos_in_range = (close - low) / range_safe

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    recent_high = high.rolling(window=exit_look, min_periods=exit_look).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["bearish_expansion"] = bearish_expansion.astype(float)
    out["prev1_bear_exp"] = prev1_bear_exp.astype(float)
    out["prev2_bear_exp"] = prev2_bear_exp.astype(float)
    out["close_pos_in_range"] = close_pos_in_range
    out["ma"] = ma
    out["recent_high"] = recent_high
    out["hold_max"] = hold_max
    return out


def generate_signals(df, atr_len, exp_mult, ma_len, exit_look, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_len)
    bar_range = high - low
    range_safe = bar_range.replace(0, np.nan)

    bearish = close < open_
    expansion = bar_range > (exp_mult * atr)
    bearish_expansion = bearish & expansion

    prev1_bear_exp = bearish_expansion.shift(1).fillna(False).astype(bool)
    prev2_bear_exp = bearish_expansion.shift(2).fillna(False).astype(bool)

    close_pos_in_range = (close - low) / range_safe
    recovers_upper_third = close_pos_in_range >= (2.0 / 3.0)

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    below_ma = close < ma

    setup = prev2_bear_exp & prev1_bear_exp & recovers_upper_third & below_ma
    setup = setup.fillna(False)

    entries = setup.shift(1).fillna(False).astype(bool)

    recent_high = high.rolling(window=exit_look, min_periods=exit_look).max()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ref_high = np.nan

    idx_positions = np.arange(n)

    for i in idx_positions:
        if in_position:
            bars_held = i - entry_idx
            exit_by_time = bars_held >= hold_max
            exit_by_breakout = (not np.isnan(entry_ref_high)) and (close.iloc[i] > entry_ref_high)
            if exit_by_time or exit_by_breakout:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ref_high = np.nan
                continue

        if (not in_position) and bool(entries.iloc[i]):
            in_position = True
            entry_idx = i
            # máximo de las exit_look barras previas a la entrada (excluyendo la barra de entrada)
            if i - 1 >= 0:
                entry_ref_high = recent_high.iloc[i - 1]
            else:
                entry_ref_high = np.nan

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits