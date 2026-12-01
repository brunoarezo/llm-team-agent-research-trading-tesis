import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "smooth_n": (3, 30, "int"),
    "lookback": (30, 250, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _activity_zscore(df_a, df_b, smooth_n, lookback):
    vol_a = df_a["volume"].astype(float)
    vol_b = df_b["volume"].astype(float)

    vol_a_safe = vol_a.clip(lower=1e-9)
    vol_b_safe = vol_b.clip(lower=1e-9)

    act_raw = np.log(vol_a_safe / vol_b_safe)
    act_smooth = act_raw.rolling(window=smooth_n, min_periods=smooth_n).mean()

    act_mean = act_smooth.rolling(window=lookback, min_periods=lookback).mean()
    act_std = act_smooth.rolling(window=lookback, min_periods=lookback).std(ddof=0)
    act_std_safe = act_std.replace(0.0, np.nan)

    act_z = (act_smooth - act_mean) / act_std_safe

    return act_raw, act_smooth, act_mean, act_std, act_z


def indicators(df_a, df_b, smooth_n, lookback, entry_z, exit_z, hold_max):
    # df_a = xagusd (plata), df_b = xauusd (oro)
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    act_raw, act_smooth, act_mean, act_std, act_z = _activity_zscore(
        df_a, df_b, smooth_n, lookback
    )

    # Retorno relativo de la plata frente al oro sobre las últimas smooth_n barras
    ret_a = close_a.pct_change(periods=smooth_n)
    ret_b = close_b.pct_change(periods=smooth_n)
    rel_move = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["activity_raw"] = act_raw
    out["activity_smooth"] = act_smooth
    out["activity_mean"] = act_mean
    out["activity_std"] = act_std
    out["activity_z"] = act_z
    out["rel_move"] = rel_move

    return out


def generate_signals(df_a, df_b, smooth_n, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, smooth_n, lookback, entry_z, exit_z, hold_max)

    act_z = ind["activity_z"]
    rel_move = ind["rel_move"]

    valid = act_z.notna() & rel_move.notna()

    spike = valid & (act_z > entry_z)
    calm = valid & (act_z.abs() < exit_z)

    # Spread caro: pico de actividad + plata ha subido relativo al oro -> vender plata, comprar oro -> CORTO spread
    raw_short_entry = spike & (rel_move > 0.0)
    # Spread barato: pico de actividad + plata ha caído relativo al oro (pánico/liquidación) -> comprar plata, vender oro -> LARGO spread
    raw_long_entry = spike & (rel_move < 0.0)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    calm_arr = calm.to_numpy()
    valid_arr = valid.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    out_long_entry = np.zeros(n, dtype=bool)
    out_long_exit = np.zeros(n, dtype=bool)
    out_short_entry = np.zeros(n, dtype=bool)
    out_short_exit = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if valid_arr[i] and raw_long_arr[i] and not raw_short_arr[i]:
                out_long_entry[i] = True
                position = 1
                bars_in_pos = 0
            elif valid_arr[i] and raw_short_arr[i] and not raw_long_arr[i]:
                out_short_entry[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (valid_arr[i] and calm_arr[i]) or bars_in_pos >= hold_max:
                out_long_exit[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid_arr[i] and calm_arr[i]) or bars_in_pos >= hold_max:
                out_short_exit[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(out_long_entry, index=idx)
    salidas_largo = pd.Series(out_long_exit, index=idx)
    entradas_corto = pd.Series(out_short_entry, index=idx)
    salidas_corto = pd.Series(out_short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto