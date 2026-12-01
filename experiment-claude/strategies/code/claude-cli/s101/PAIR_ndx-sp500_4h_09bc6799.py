import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),        # ventana de rango verdadero (ATR) para la volatilidad relativa
    "lookback": (20, 150, "int"),   # ventana de la media/desvío del ratio de volatilidad y del log-ratio
    "entry_k": (1.0, 3.0, "float"), # desviaciones para considerar el spread de volatilidad "caro"/"barato"
    "exit_k": (0.1, 0.9, "float"),  # banda alrededor de la media del ratio que dispara el cierre por reversión
    "max_hold": (5, 60, "int"),     # barras máximas en posición antes de forzar el cierre
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, vol_n, lookback, entry_k, exit_k, max_hold):
    idx = df_a.index

    tr_a = _true_range(df_a)
    tr_b = _true_range(df_b)

    atr_a = tr_a.rolling(vol_n, min_periods=vol_n).mean()
    atr_b = tr_b.rolling(vol_n, min_periods=vol_n).mean()

    vol_rel_a = atr_a / df_a["close"]
    vol_rel_b = atr_b / df_b["close"]

    vol_rel_b_safe = vol_rel_b.replace(0.0, np.nan)
    ratio = vol_rel_a / vol_rel_b_safe

    ratio_mean = ratio.rolling(lookback, min_periods=lookback).mean()
    ratio_std = ratio.rolling(lookback, min_periods=lookback).std()
    ratio_std_safe = ratio_std.replace(0.0, np.nan)
    ratio_z = (ratio - ratio_mean) / ratio_std_safe

    log_ratio = np.log(df_a["close"] / df_b["close"])
    log_ratio_mean = log_ratio.rolling(lookback, min_periods=lookback).mean()

    expensive = (ratio_z > entry_k) & (log_ratio > log_ratio_mean)
    cheap = (ratio_z < -entry_k) & (log_ratio < log_ratio_mean)

    raw_entry_long = cheap.fillna(False)
    raw_entry_short = expensive.fillna(False)

    n = len(idx)
    positions = np.arange(n)
    entry_dir = np.where(raw_entry_long.to_numpy(), 1,
                          np.where(raw_entry_short.to_numpy(), -1, 0))

    entry_dir_series = pd.Series(entry_dir, index=idx)
    side = entry_dir_series.replace(0, np.nan).ffill().fillna(0.0)

    last_entry_pos = pd.Series(
        np.where(entry_dir != 0, positions, np.nan), index=idx
    ).ffill()
    bars_since_entry = pd.Series(positions, index=idx) - last_entry_pos

    reversion_exit = (ratio_z.abs() <= exit_k).fillna(False)
    hold_exceeded = (bars_since_entry >= max_hold).fillna(False)

    out = pd.DataFrame(index=idx)
    out["vol_rel_a"] = vol_rel_a
    out["vol_rel_b"] = vol_rel_b
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["ratio_z"] = ratio_z
    out["log_ratio"] = log_ratio
    out["log_ratio_mean"] = log_ratio_mean
    out["side"] = side
    out["bars_since_entry"] = bars_since_entry
    out["reversion_exit"] = reversion_exit
    out["hold_exceeded"] = hold_exceeded
    out["raw_entry_long"] = raw_entry_long
    out["raw_entry_short"] = raw_entry_short

    return out


def generate_signals(df_a, df_b, vol_n, lookback, entry_k, exit_k, max_hold):
    ind = indicators(df_a, df_b, vol_n, lookback, entry_k, exit_k, max_hold)

    side = ind["side"]
    reversion_exit = ind["reversion_exit"]
    hold_exceeded = ind["hold_exceeded"]

    exit_condition = reversion_exit | hold_exceeded

    salidas_largo = (side == 1.0) & exit_condition
    salidas_corto = (side == -1.0) & exit_condition

    any_exit = salidas_largo | salidas_corto

    entradas_largo = ind["raw_entry_long"] & ~any_exit
    entradas_corto = ind["raw_entry_short"] & ~any_exit

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto