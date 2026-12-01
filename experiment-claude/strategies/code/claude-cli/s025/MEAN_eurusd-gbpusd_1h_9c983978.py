import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "max_barras": (4, 24, "int"),
}


def _residuo(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def _sesion_liquida(index):
    # Solapamiento Londres-Nueva York, en hora UTC del índice (asumido UTC)
    h = index.hour
    return (h >= 12) & (h < 16)


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras):
    idx = df_a.index

    s = _residuo(df_a, df_b)

    m = s.rolling(ventana, min_periods=ventana).mean().shift(1)
    d = s.rolling(ventana, min_periods=ventana).std(ddof=0).shift(1)
    s_prev = s.shift(1)

    z = (s_prev - m) / d.replace(0, np.nan)

    d_hist_med = d.rolling(4 * ventana, min_periods=4 * ventana).median()
    regimen_ok = d < d_hist_med

    sesion_ok = _sesion_liquida(idx)
    # la condición de sesión aplica sobre la barra t-1 (la última cerrada usada en la señal)
    sesion_ok_prev = pd.Series(sesion_ok, index=idx).shift(1).astype("boolean")

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media"] = m
    out["desv"] = d
    out["z"] = z
    out["desv_mediana_4v"] = d_hist_med
    out["regimen_ok"] = regimen_ok
    out["sesion_ok"] = sesion_ok_prev.fillna(False)

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, max_barras)
    idx = df_a.index
    n = len(idx)

    z = ind["z"]
    filtro = (ind["regimen_ok"] & ind["sesion_ok"]).fillna(False)

    z_valido = z.notna()

    cond_barato = z_valido & filtro & (z < -umbral_z_entrada)
    cond_caro = z_valido & filtro & (z > umbral_z_entrada)
    cond_vuelta = z_valido & (z.abs() < umbral_z_salida)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    barato = cond_barato.to_numpy()
    caro = cond_caro.to_numpy()
    vuelta = cond_vuelta.to_numpy()
    z_valid_arr = z_valido.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for t in range(n):
        if en_largo:
            barras_en_pos += 1
            salir = (z_valid_arr[t] and vuelta[t]) or (barras_en_pos >= max_barras)
            if salir:
                sal_l[t] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (z_valid_arr[t] and vuelta[t]) or (barras_en_pos >= max_barras)
            if salir:
                sal_c[t] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if barato[t]:
                ent_l[t] = True
                en_largo = True
                barras_en_pos = 0
            elif caro[t]:
                ent_c[t] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto