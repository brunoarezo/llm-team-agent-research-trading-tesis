import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
}


def _compute_core(df_a, df_b, z_len, vol_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    sma = spread.rolling(window=z_len, min_periods=z_len).mean()
    std = spread.rolling(window=z_len, min_periods=z_len).std()

    long_len = 4 * z_len
    std_long = spread.rolling(window=long_len, min_periods=long_len).std()

    z = (spread - sma) / std.replace(0, np.nan)

    # Filtro de régimen: solo operar si la dispersión reciente no está en
    # expansión extrema frente a su historia larga (evita entrar en rupturas
    # estructurales / revaluaciones, solo en dislocaciones de liquidación).
    regime_ok = std < (vol_mult * std_long)

    return spread, sma, std, std_long, z, regime_ok


def indicators(df_a, df_b, z_len, z_entry, z_exit, z_stop, vol_mult):
    spread, sma, std, std_long, z, regime_ok = _compute_core(df_a, df_b, z_len, vol_mult)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_sma"] = sma
    out["spread_std"] = std
    out["spread_std_long"] = std_long
    out["z"] = z
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, z_stop, vol_mult):
    spread, sma, std, std_long, z, regime_ok = _compute_core(df_a, df_b, z_len, vol_mult)

    # Evaluado sobre la barra previa cerrada: nada de información futura.
    z_prev = z.shift(1)
    regime_ok_prev = regime_ok.shift(1)

    valid = z_prev.notna() & regime_ok_prev.notna()

    cheap = valid & regime_ok_prev & (z_prev <= -z_entry)
    expensive = valid & regime_ok_prev & (z_prev >= z_entry)

    entradas_largo = cheap & (~expensive)
    entradas_corto = expensive & (~cheap)

    z_abs_prev = z_prev.abs()
    salidas_largo = z_abs_prev <= z_exit
    salidas_corto = z_abs_prev <= z_exit

    stop_hit = z_abs_prev >= z_stop
    salidas_largo = salidas_largo | stop_hit
    salidas_corto = salidas_corto | stop_hit

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto