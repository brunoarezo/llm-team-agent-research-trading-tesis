import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "jump_atr": (0.5, 3.0, "float"),
    "atr_len": (10, 60, "int"),
    "trend_len": (30, 200, "int"),
    "target_atr": (1.5, 6.0, "float"),
    "hold_max": (5, 50, "int"),
}


def _operable_mask(df):
    # Barras cuya hora de broker no es 00:00
    return df.index.hour != 0


def indicators(df, jump_atr, atr_len, trend_len, target_atr, hold_max):
    mask = _operable_mask(df)
    sub = df.loc[mask]

    close = sub["close"]
    high = sub["high"]
    low = sub["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    # ATR0: ATR hasta la barra t-1, SIN incluir la barra del salto (t)
    atr0 = atr.shift(1)

    sma = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_prev10 = sma.shift(10)

    jump = close - prev_close

    out_sub = pd.DataFrame(
        {
            "close_op": close,
            "jump": jump,
            "atr0": atr0,
            "sma": sma,
            "sma_prev10": sma_prev10,
        },
        index=sub.index,
    )

    # Realineado al índice completo del df; las barras no operables (00:00)
    # quedan en NaN, ya que ni disparan ni escalan nada.
    out = out_sub.reindex(df.index)
    return out


def generate_signals(df, jump_atr, atr_len, trend_len, target_atr, hold_max):
    ind = indicators(df, jump_atr, atr_len, trend_len, target_atr, hold_max)
    mask = _operable_mask(df)
    sub_idx = df.index[mask]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_sub = ind.loc[sub_idx, "close_op"]
    jump_sub = ind.loc[sub_idx, "jump"]
    atr0_sub = ind.loc[sub_idx, "atr0"]
    sma_sub = ind.loc[sub_idx, "sma"]
    sma_prev10_sub = ind.loc[sub_idx, "sma_prev10"]

    n = len(sub_idx)

    in_position = False
    entry_price = None
    entry_atr = None
    entry_i = None

    for i in range(1, n):
        idx_t = sub_idx[i]

        if not in_position:
            a0 = atr0_sub.iloc[i]
            s0 = sma_sub.iloc[i]
            s10 = sma_prev10_sub.iloc[i]
            j = jump_sub.iloc[i]
            c = close_sub.iloc[i]

            if pd.isna(a0) or pd.isna(s0) or pd.isna(s10) or pd.isna(j):
                continue

            cond1 = j >= jump_atr * a0
            cond2 = c > s0
            cond3 = s0 > s10

            if cond1 and cond2 and cond3:
                entries.loc[idx_t] = True
                in_position = True
                entry_price = c
                entry_atr = a0
                entry_i = i
        else:
            c = close_sub.iloc[i]
            bars_held = i - entry_i

            hit_target = c >= entry_price + target_atr * entry_atr
            hit_stop = c <= entry_price - 1.5 * entry_atr
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.loc[idx_t] = True
                in_position = False
                entry_price = None
                entry_atr = None
                entry_i = None

    return entries, exits