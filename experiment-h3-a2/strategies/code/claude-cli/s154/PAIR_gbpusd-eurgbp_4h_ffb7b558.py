import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 80, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_lookback": (50, 400, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_lookback):
    # df_a = gbpusd (cable), df_b = eurgbp (cruce)
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    # La libra entra con signo opuesto en gbpusd y en eurgbp, así que la SUMA
    # de los log-precios aísla el componente euro/dólar (el "spread" del par).
    s = np.log(close_a) + np.log(close_b)

    media_s = s.rolling(ventana).mean()
    sigma_s = s.rolling(ventana).std()
    z = (s - media_s) / sigma_s

    # Régimen: solo se opera si la volatilidad reciente del spread está por
    # encima de su mediana de largo plazo (evita dislocaciones en rango muerto).
    sigma_mediana = sigma_s.rolling(vol_lookback).median()
    regime_ok = sigma_s > sigma_mediana

    out = pd.DataFrame(
        {
            "s": s,
            "media_s": media_s,
            "sigma_s": sigma_s,
            "z": z,
            "sigma_mediana": sigma_mediana,
            "regime_ok": regime_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_lookback)
    z_vals = ind["z"].to_numpy()
    regime_vals = ind["regime_ok"].to_numpy()
    n = len(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = np.isfinite(zi)
        regime_i = bool(regime_vals[i])

        if position == 0:
            if valid and regime_i and zi < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif valid and regime_i and zi > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (valid and abs(zi) < z_salida) or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid and abs(zi) < z_salida) or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )