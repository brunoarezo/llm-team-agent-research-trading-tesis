import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "ventana_vol": (30, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _compute_dnorm(df_a, df_b, ventana, ventana_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    r1 = log_ret_a.rolling(window=ventana, min_periods=ventana).sum()
    r2 = (-log_ret_b).rolling(window=ventana, min_periods=ventana).sum()

    d = r1 - r2
    d_std = d.rolling(window=ventana_vol, min_periods=ventana_vol).std()

    d_norm = d / d_std

    vol_pct80 = d_std.rolling(window=ventana_vol, min_periods=ventana_vol).quantile(0.8)

    return d, d_std, d_norm, vol_pct80


def indicators(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    d, d_std, d_norm, vol_pct80 = _compute_dnorm(df_a, df_b, ventana, ventana_vol)

    regimen_ok = d_std < vol_pct80

    out = pd.DataFrame(index=df_a.index)
    out["r1"] = np.log(df_a["close"] / df_a["close"].shift(1)).rolling(
        window=ventana, min_periods=ventana
    ).sum()
    out["r2"] = (-np.log(df_b["close"] / df_b["close"].shift(1))).rolling(
        window=ventana, min_periods=ventana
    ).sum()
    out["d"] = d
    out["d_std"] = d_std
    out["d_norm"] = d_norm
    out["vol_pct80"] = vol_pct80
    out["regimen_ok"] = regimen_ok

    return out


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    d, d_std, d_norm, vol_pct80 = _compute_dnorm(df_a, df_b, ventana, ventana_vol)
    regimen_ok = d_std < vol_pct80

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    d_norm_vals = d_norm.to_numpy()
    regimen_vals = regimen_ok.to_numpy()

    valid = ~np.isnan(d_norm_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        dn = d_norm_vals[i]
        ok_regimen = bool(regimen_vals[i]) if not np.isnan(regimen_vals[i]) else False

        if posicion == 0:
            if ok_regimen and dn < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ok_regimen and dn > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(dn) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(dn) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto