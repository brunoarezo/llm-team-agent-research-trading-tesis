import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 40, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "exit_ma": (3, 30, "int"),
    "hold_max": (3, 40, "int"),
    "range_frac": (0.15, 0.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, atr_n, k_atr, exit_ma, hold_max, range_frac):
    # df_a = xagusd (plata), df_b = xauusd (oro)
    beta_ref = 0.6
    div_frac = 0.5

    close_ag = df_a["close"]
    close_au = df_b.reindex(df_a.index).ffill()["close"]

    ret_ag = np.log(close_ag / close_ag.shift(1))
    ret_au = np.log(close_au / close_au.shift(1))

    tr_ag = _true_range(df_a)
    atr_ag = tr_ag.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_pct = atr_ag / close_ag.shift(1)

    bar_range = (df_a["high"] - df_a["low"]).replace(0, np.nan)
    close_pos = (df_a["close"] - df_a["low"]) / bar_range

    threshold_ag = -k_atr * atr_pct
    threshold_au = beta_ref * ret_ag * div_frac

    exit_ma_series = close_ag.rolling(window=exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df_a.index)
    out["ret_ag"] = ret_ag
    out["ret_au"] = ret_au
    out["atr_pct"] = atr_pct
    out["threshold_ag"] = threshold_ag
    out["threshold_au"] = threshold_au
    out["close_pos"] = close_pos
    out["exit_ma"] = exit_ma_series
    out["close_ag"] = close_ag
    return out


def generate_signals(df_a, df_b, atr_n, k_atr, exit_ma, hold_max, range_frac):
    ind = indicators(df_a, df_b, atr_n, k_atr, exit_ma, hold_max, range_frac)

    cond_drop = ind["ret_ag"] < ind["threshold_ag"]
    cond_idio = ind["ret_au"] > ind["threshold_au"]
    cond_lowclose = ind["close_pos"] < range_frac

    valid = cond_drop & cond_idio & cond_lowclose
    valid = valid.fillna(False)

    entries_long = valid.copy()
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    close_ag = ind["close_ag"]
    exit_ma_series = ind["exit_ma"]

    in_position = False
    bars_held = 0

    idx = df_a.index
    for i in range(len(idx)):
        ts = idx[i]

        if in_position:
            bars_held += 1
            above_ma = (
                not pd.isna(exit_ma_series.iloc[i])
                and close_ag.iloc[i] > exit_ma_series.iloc[i]
            )
            timed_out = bars_held >= hold_max

            if above_ma or timed_out:
                exits_long.iloc[i] = True
                in_position = False
                bars_held = 0
                # no permitir entrada nueva en la misma barra de salida
                entries_long.iloc[i] = False
            else:
                entries_long.iloc[i] = False
        else:
            if entries_long.iloc[i]:
                in_position = True
                bars_held = 0

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)

    return entries_long, exits_long, entries_short, exits_short