import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (8, 48, "int"),
    "ret_z": (-2.5, -1.0, "float"),
    "vol_ratio": (0.6, 1.0, "float"),
    "hold_bars": (16, 96, "int"),
}


def indicators(df, lookback, ret_z, vol_ratio, hold_bars):
    close = df["close"]
    low = df["low"]

    ret_1 = close.pct_change()

    # Retorno acumulado de las ultimas `lookback` barras
    cum_ret = close / close.shift(lookback) - 1.0

    # Volatilidad realizada en ventanas rolling (std de retornos de 1 barra)
    vol_short_window = max(int(lookback / 4), 2)
    vol_short = ret_1.rolling(vol_short_window).std()
    vol_long = ret_1.rolling(lookback).std()
    vol_ratio_val = vol_short / vol_long.replace(0.0, np.nan)

    # Z-score del retorno acumulado, usando las ultimas 500 barras de
    # retornos acumulados de `lookback` barras como referencia de dispersion
    cum_ret_std_500 = cum_ret.rolling(500, min_periods=lookback * 2).std()
    cum_ret_mean_500 = cum_ret.rolling(500, min_periods=lookback * 2).mean()
    ret_zscore = (cum_ret - cum_ret_mean_500) / cum_ret_std_500.replace(0.0, np.nan)

    # Actividad de tics (volumen) de la ultima barra vs su media de lookback barras
    vol_col = df["volume"]
    vol_mean_lookback = vol_col.rolling(lookback).mean()
    vol_activity_ratio = vol_col / vol_mean_lookback.replace(0.0, np.nan)

    # Confirmacion: close actual vs low de la barra anterior
    prev_low = low.shift(1)
    close_above_prev_low = (close > prev_low).astype(float)

    # Maximo de close de las lookback barras previas a la entrada (sin la barra actual)
    prior_max_close = close.shift(1).rolling(lookback).max()

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["ret_zscore"] = ret_zscore
    out["vol_ratio_val"] = vol_ratio_val
    out["vol_activity_ratio"] = vol_activity_ratio
    out["close_above_prev_low"] = close_above_prev_low
    out["prior_max_close"] = prior_max_close
    return out


def generate_signals(df, lookback, ret_z, vol_ratio, hold_bars):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, lookback, ret_z, vol_ratio, hold_bars)

    cond_drop = ind["ret_zscore"] < ret_z
    cond_vol_contraction = ind["vol_ratio_val"] < vol_ratio
    cond_activity_contraction = ind["vol_activity_ratio"] < 1.0
    cond_confirm = close > low.shift(1)

    raw_entry = (
        cond_drop
        & cond_vol_contraction
        & cond_activity_contraction
        & cond_confirm
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    prior_max_close = ind["prior_max_close"].values
    close_vals = close.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    target_max = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if bars_held >= hold_bars:
                exit_now = True
            elif not np.isnan(target_max) and close_vals[i] >= target_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_max = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_max = prior_max_close[i]

    return entries, exits