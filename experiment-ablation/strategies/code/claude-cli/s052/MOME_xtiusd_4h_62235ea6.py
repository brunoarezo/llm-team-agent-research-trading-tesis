import pandas as pd
import numpy as np

PARAM_SPACE = {
    "form_corta": (10, 30, "int"),
    "breakout_lookback": (6, 20, "int"),
    "form_media": (40, 90, "int"),
    "exit_lookback": (3, 12, "int"),
    "atr_mult": (1.2, 3.0, "float"),
}


def indicators(df, form_corta, breakout_lookback, form_media, exit_lookback, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    r_corto = close / close.shift(form_corta) - 1.0
    r_medio = close / close.shift(form_media) - 1.0

    breakout_level = high.rolling(breakout_lookback).max().shift(1)
    exit_level = low.rolling(exit_lookback).min().shift(1)

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean()
    atr_avg50 = atr14.rolling(50).mean()

    out = pd.DataFrame(
        {
            "r_corto": r_corto,
            "r_medio": r_medio,
            "breakout_level": breakout_level,
            "exit_level": exit_level,
            "atr14": atr14,
            "atr_avg50": atr_avg50,
        },
        index=df.index,
    )
    return out


def generate_signals(df, form_corta, breakout_lookback, form_media, exit_lookback, atr_mult):
    ind = indicators(df, form_corta, breakout_lookback, form_media, exit_lookback, atr_mult)
    close = df["close"]

    r_corto = ind["r_corto"]
    r_medio = ind["r_medio"]
    breakout_level = ind["breakout_level"]
    exit_level = ind["exit_level"]
    atr14 = ind["atr14"]
    atr_avg50 = ind["atr_avg50"]

    vol_ok = atr14 < (atr_mult * atr_avg50)

    entry_cond = (
        (r_corto > 0)
        & (close > breakout_level)
        & (r_medio > 0)
        & vol_ok
    ).fillna(False)

    trailing_exit_cond = (close < exit_level).fillna(False)
    momentum_exit_cond = (r_corto < 0).fillna(False)

    max_hold_bars = 12
    n = len(df)

    entry_vals = entry_cond.to_numpy()
    trailing_vals = trailing_exit_cond.to_numpy()
    momentum_vals = momentum_exit_cond.to_numpy()

    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_list[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_now = trailing_vals[i] or momentum_vals[i] or (bars_in_position >= max_hold_bars)
            if exit_now:
                exits_list[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits