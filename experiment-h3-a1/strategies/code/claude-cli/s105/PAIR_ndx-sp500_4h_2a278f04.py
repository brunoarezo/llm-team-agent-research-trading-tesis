import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "vol_window": (20, 100, "int"),
    "k": (1.0, 3.0, "float"),
    "vol_mult": (1.05, 1.8, "float"),
    "exit_frac": (0.1, 0.6, "float"),
}


def indicators(df_a, df_b, lookback, vol_window, k, vol_mult, exit_frac):
    lookback = int(lookback)
    vol_window = int(vol_window)

    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    r_a = log_close_a - log_close_a.shift(lookback)
    r_b = log_close_b - log_close_b.shift(lookback)

    d = r_a - r_b
    sd_d = d.rolling(vol_window).std()

    ret_a = log_close_a.diff()
    ret_b = log_close_b.diff()

    rvol_a = ret_a.rolling(lookback).std()
    rvol_b = ret_b.rolling(lookback).std()
    rvol_ratio = rvol_a / rvol_b

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["sd_d"] = sd_d
    out["rvol_a"] = rvol_a
    out["rvol_b"] = rvol_b
    out["rvol_ratio"] = rvol_ratio
    out["upper_band"] = k * sd_d
    out["lower_band"] = -k * sd_d
    out["exit_band"] = exit_frac * k * sd_d
    return out


def generate_signals(df_a, df_b, lookback, vol_window, k, vol_mult, exit_frac):
    ind = indicators(df_a, df_b, lookback, vol_window, k, vol_mult, exit_frac)

    d = ind["d"]
    sd_d = ind["sd_d"]
    rvol_ratio = ind["rvol_ratio"]

    valid = sd_d.notna() & rvol_ratio.notna() & (sd_d > 0)

    # Spread CARO: d estirado al alza (ndx se disparó vs sp500) -> corto spread
    # (vender ndx=A, comprar sp500=B)
    excess_vol_up = rvol_ratio > vol_mult
    short_entry_cond = valid & (d > k * sd_d) & excess_vol_up

    # Spread BARATO: d estirado a la baja -> largo spread
    # (comprar ndx=A, vender sp500=B)
    excess_vol_down = rvol_ratio > vol_mult
    long_entry_cond = valid & (d < -k * sd_d) & excess_vol_down

    entradas_largo = long_entry_cond & (~short_entry_cond)
    entradas_corto = short_entry_cond & (~long_entry_cond)

    exit_band = ind["exit_band"]
    sign_change = (d * d.shift(1)) < 0
    small_dev = d.abs() < exit_band

    salidas_largo = valid & ((sign_change) | (small_dev))
    salidas_corto = valid & ((sign_change) | (small_dev))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto