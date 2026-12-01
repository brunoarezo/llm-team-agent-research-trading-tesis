import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (30, 150, "int"),
    "p_low": (5.0, 30.0, "float"),
    "p_exit": (35.0, 50.0, "float"),
    "n_ret": (2, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def _spread_percentile(spread, lookback):
    def rank_pct(window):
        last = window[-1]
        return 100.0 * (np.sum(window <= last) - 1) / (len(window) - 1) if len(window) > 1 else np.nan

    return spread.rolling(window=lookback, min_periods=lookback).apply(rank_pct, raw=True)


def indicators(df_a, df_b, lookback, p_low, p_exit, n_ret, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    percentile = _spread_percentile(spread, lookback)

    ret_a_abs = log_a.diff(n_ret).abs()
    ret_b_abs = log_b.diff(n_ret).abs()
    single_leg_a = ret_a_abs > ret_b_abs
    single_leg_b = ret_b_abs > ret_a_abs

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["percentile"] = percentile
    out["ret_a_abs"] = ret_a_abs
    out["ret_b_abs"] = ret_b_abs
    out["single_leg_a"] = single_leg_a
    out["single_leg_b"] = single_leg_b
    out["p_low"] = p_low
    out["p_high"] = 100.0 - p_low
    out["p_exit_low"] = p_exit
    out["p_exit_high"] = 100.0 - p_exit
    return out


def generate_signals(df_a, df_b, lookback, p_low, p_exit, n_ret, hold_max):
    ind = indicators(df_a, df_b, lookback, p_low, p_exit, n_ret, hold_max)
    percentile = ind["percentile"]
    single_leg_a = ind["single_leg_a"]
    single_leg_b = ind["single_leg_b"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = percentile.notna()

    # Spread barato -> largo eurusd / corto gbpusd. La pata que se movio de mas
    # fue eurusd (dislocacion propia de la pata a) cuando el spread cae.
    raw_long_entry = valid & (percentile < p_low) & single_leg_a
    # Spread caro -> corto eurusd / largo gbpusd. La pata que se movio de mas
    # fue gbpusd cuando el spread sube.
    raw_short_entry = valid & (percentile > (100.0 - p_low)) & single_leg_b

    central_zone = valid & (percentile >= p_exit) & (percentile <= (100.0 - p_exit))

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid.iloc[i]:
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if raw_long_entry.iloc[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_entry.iloc[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if central_zone.iloc[i] or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if central_zone.iloc[i] or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto