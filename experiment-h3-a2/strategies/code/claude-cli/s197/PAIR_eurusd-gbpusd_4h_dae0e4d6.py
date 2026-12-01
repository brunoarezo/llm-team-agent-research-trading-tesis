import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "pct_dispersion": (0.3, 0.8, "float"),
}


def _preparar_precios(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)
    return idx, close_a, close_b


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, pct_dispersion):
    idx, close_a, close_b = _preparar_precios(df_a, df_b)

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    cov_ab = ret_a.rolling(ventana, min_periods=ventana).cov(ret_b)
    var_b = ret_b.rolling(ventana, min_periods=ventana).var()
    beta = cov_ab / var_b

    residuo_barra = ret_a - beta * ret_b
    res = residuo_barra.rolling(ventana, min_periods=ventana).sum()

    media_res = res.rolling(ventana, min_periods=ventana).mean()
    std_res = res.rolling(ventana, min_periods=ventana).std()

    z = (res - media_res) / std_res

    ventana_dispersion = 250
    umbral_dispersion = std_res.rolling(
        ventana_dispersion, min_periods=ventana
    ).quantile(pct_dispersion)
    filtro_dispersion = std_res > umbral_dispersion

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["beta"] = beta
    out["residuo_barra"] = residuo_barra
    out["res"] = res
    out["media_res"] = media_res
    out["std_res"] = std_res
    out["z"] = z
    out["umbral_dispersion"] = umbral_dispersion
    out["filtro_dispersion"] = filtro_dispersion.astype(bool)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, pct_dispersion):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, pct_dispersion)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    filtro = ind["filtro_dispersion"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        fi = filtro[i]

        if math.isnan(zi):
            continue

        if posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if bool(fi) and zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif bool(fi) and zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto