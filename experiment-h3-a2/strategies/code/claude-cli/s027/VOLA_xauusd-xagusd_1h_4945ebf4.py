import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, n_atr, k, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    tr_a = _true_range(a)
    tr_b = _true_range(b)

    # ATR medido SOLO con barras ya cerradas hasta la barra anterior:
    # rolling(n_atr) usa la TR de la barra t, así que se shiftea 1 para
    # que el ATR disponible en t solo contenga información hasta t-1.
    atr_a = tr_a.rolling(n_atr).mean().shift(1)
    atr_b = tr_b.rolling(n_atr).mean().shift(1)
    atr_a = atr_a.replace(0.0, np.nan)
    atr_b = atr_b.replace(0.0, np.nan)

    ret_a = a["close"].diff()
    ret_b = b["close"].diff()

    retnorm_a = ret_a / atr_a
    retnorm_b = ret_b / atr_b

    diff = retnorm_b - retnorm_a

    out = pd.DataFrame(
        {
            "tr_a": tr_a,
            "tr_b": tr_b,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "ret_a": ret_a,
            "ret_b": ret_b,
            "retnorm_a": retnorm_a,
            "retnorm_b": retnorm_b,
            "diff": diff,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_atr, k, hold_bars):
    ind = indicators(df_a, df_b, n_atr, k, hold_bars)
    idx = ind.index
    diff = ind["diff"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo b, corto a), -1 = corto spread
    entry_i = None
    cum_diff = 0.0

    diff_vals = diff.to_numpy()
    n = len(idx)

    for i in range(n):
        d = diff_vals[i]

        if position == 0:
            if np.isnan(d):
                continue
            if d < -k:
                entries_long.iloc[i] = True
                position = 1
                entry_i = i
                cum_diff = 0.0
            elif d > k:
                entries_short.iloc[i] = True
                position = -1
                entry_i = i
                cum_diff = 0.0
        else:
            dd = 0.0 if np.isnan(d) else d
            cum_diff += dd
            bars_held = i - entry_i

            crossed_zero = (position == 1 and cum_diff >= 0.0) or (
                position == -1 and cum_diff <= 0.0
            )
            timed_out = bars_held >= hold_bars

            if crossed_zero or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_i = None
                cum_diff = 0.0

    return entries_long, exits_long, entries_short, exits_short