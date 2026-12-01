import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_long": (60, 400, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.2, 1.5, "float"),
    "hold_bars": (10, 120, "int"),
    "slope_lag_div": (2, 8, "int"),
}


def _ratio_stats(df_a, df_b, ma_long, slope_lag_div):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media_larga = log_ratio.rolling(window=ma_long, min_periods=ma_long).mean()
    sigma = log_ratio.rolling(window=ma_long, min_periods=ma_long).std()

    d = log_ratio - media_larga
    z = d / sigma

    lag = max(int(ma_long // slope_lag_div), 1)
    slope = media_larga - media_larga.shift(lag)

    return log_ratio, media_larga, sigma, d, z, slope


def indicators(df_a, df_b, ma_long, z_entry, z_exit, hold_bars, slope_lag_div):
    log_ratio, media_larga, sigma, d, z, slope = _ratio_stats(
        df_a, df_b, ma_long, slope_lag_div
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_larga"] = media_larga
    out["sigma"] = sigma
    out["d"] = d
    out["z"] = z
    out["slope"] = slope
    return out


def generate_signals(df_a, df_b, ma_long, z_entry, z_exit, hold_bars, slope_lag_div):
    log_ratio, media_larga, sigma, d, z, slope = _ratio_stats(
        df_a, df_b, ma_long, slope_lag_div
    )

    idx = df_a.index
    n = len(idx)

    valid = z.notna() & slope.notna()

    # Condiciones de entrada crudas (antes de exclusividad y estado)
    barato = valid & (z < -z_entry) & (slope >= 0)   # spread barato: comprar A / vender B (largo)
    caro = valid & (z > z_entry) & (slope <= 0)      # spread caro: vender A / comprar B (corto)

    z_arr = z.to_numpy()
    barato_arr = barato.to_numpy()
    caro_arr = caro.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_arr[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if barato_arr[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_arr[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_por_reversion = z_valido and (zi > -z_exit)
            salir_por_tiempo = barras_en_pos >= hold_bars
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_por_reversion = z_valido and (zi < z_exit)
            salir_por_tiempo = barras_en_pos >= hold_bars
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto