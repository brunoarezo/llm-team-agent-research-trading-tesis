import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_n": (20, 150, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_mult": (1.2, 4.0, "float"),
}


def _spread_and_zscore(df_a, df_b, lookback, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    spread = ret_a - ret_b

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    return spread, mean, std, zscore


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, vol_mult):
    spread, mean, std, zscore = _spread_and_zscore(df_a, df_b, lookback, z_n)

    realized_vol = spread.rolling(window=z_n, min_periods=z_n).std()
    vol_median_200 = realized_vol.rolling(window=200, min_periods=50).median()
    vol_ratio = realized_vol / vol_median_200.replace(0.0, np.nan)
    regime_ok = vol_ratio <= vol_mult

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median_200"] = vol_median_200
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = regime_ok

    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, vol_mult):
    ind = indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, vol_mult)

    zscore = ind["zscore"]
    regime_ok = ind["regime_ok"].fillna(False)

    valid = zscore.notna()

    entradas_largo = valid & regime_ok & (zscore < -z_entry)
    entradas_corto = valid & regime_ok & (zscore > z_entry)

    # Asegura exclusividad estricta (por seguridad numérica en el borde)
    both = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~both
    entradas_corto = entradas_corto & ~both

    salidas_largo = valid & (zscore >= -z_exit)
    salidas_corto = valid & (zscore <= z_exit)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto