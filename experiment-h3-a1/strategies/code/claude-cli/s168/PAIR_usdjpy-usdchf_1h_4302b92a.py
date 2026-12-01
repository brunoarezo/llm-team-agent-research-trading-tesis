import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (60, 400, "int"),
    "lookback": (60, 200, "int"),
    "entry_z": (1.5, 3.0, "float"),
    "cross_window": (10, 50, "int"),
    "hold_max": (24, 240, "int"),
}


def indicators(df_a, df_b, vol_window, lookback, entry_z, cross_window, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = ret_a.rolling(vol_window).std()
    vol_b = ret_b.rolling(vol_window).std()

    # retornos estandarizados por su propia volatilidad realizada
    std_ret_a = ret_a / vol_a.replace(0.0, np.nan)
    std_ret_b = ret_b / vol_b.replace(0.0, np.nan)

    # retorno acumulado estandarizado por pata (base común: exposición a usd)
    cum_a = std_ret_a.cumsum()
    cum_b = std_ret_b.cumsum()

    spread = cum_a - cum_b
    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)
    z_ma = z.rolling(cross_window).mean()

    spread_ret = spread.diff()
    spread_ret_vol = spread_ret.rolling(cross_window).std()
    shock_ratio = spread_ret.abs() / spread_ret_vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["cum_a"] = cum_a
    out["cum_b"] = cum_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["z_ma"] = z_ma
    out["spread_ret"] = spread_ret
    out["spread_ret_vol"] = spread_ret_vol
    out["shock_ratio"] = shock_ratio
    out["entry_threshold_long"] = -entry_z
    out["entry_threshold_short"] = entry_z
    out["hold_max_bars"] = hold_max

    return out


def generate_signals(df_a, df_b, vol_window, lookback, entry_z, cross_window, hold_max):
    ind = indicators(df_a, df_b, vol_window, lookback, entry_z, cross_window, hold_max)

    idx = df_a.index
    z = ind["z"]
    z_ma = ind["z_ma"]
    shock_ratio = ind["shock_ratio"]

    raw_long_entry = (z < -entry_z) & (shock_ratio > 0.4)
    raw_short_entry = (z > entry_z) & (shock_ratio > 0.4)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_ma_vals = z_ma.to_numpy()
    long_cond = raw_long_entry.to_numpy()
    short_cond = raw_short_entry.to_numpy()

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    bars_held = 0
    prev_z = np.nan
    prev_z_ma = np.nan

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]
        zma_i = z_ma_vals[i]
        valid = not (np.isnan(zi) or np.isnan(zma_i))
        has_prev = not (np.isnan(prev_z) or np.isnan(prev_z_ma))

        position_start = position  # posicion con la que se llega a esta barra

        if position == 1:
            bars_held += 1
            cross_up = valid and has_prev and (prev_z <= prev_z_ma) and (zi > zma_i)
            if cross_up or bars_held >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            cross_down = valid and has_prev and (prev_z >= prev_z_ma) and (zi < zma_i)
            if cross_down or bars_held >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

        # solo se evalua una nueva entrada si ya se estaba plano al llegar a esta
        # barra (evita revertir posicion dentro de la misma barra del cierre)
        if position_start == 0 and valid:
            if long_cond[i] and not short_cond[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif short_cond[i] and not long_cond[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

        prev_z = zi
        prev_z_ma = zma_i

    return entries_long, exits_long, entries_short, exits_short