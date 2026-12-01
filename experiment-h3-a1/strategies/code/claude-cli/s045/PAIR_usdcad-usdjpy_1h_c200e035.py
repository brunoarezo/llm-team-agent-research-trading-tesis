import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "n_vol": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _log_spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    # normalizar cada serie por su propio nivel al inicio de la ventana
    norm_a = log_a - log_a.iloc[0]
    norm_b = log_b - log_b.iloc[0]
    return norm_a - norm_b


def indicators(df_a, df_b, ventana, n_vol, z_entrada, z_salida, hold_max):
    s = _log_spread(df_a, df_b)

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv.replace(0, np.nan)

    vol_reciente = s.rolling(n_vol, min_periods=n_vol).std()
    vol_mediana_largo = vol_reciente.expanding(min_periods=n_vol).median()

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_reciente"] = vol_reciente
    out["vol_mediana_largo"] = vol_mediana_largo
    return out


def generate_signals(df_a, df_b, ventana, n_vol, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, n_vol, z_entrada, z_salida, hold_max)
    z = ind["z"]
    vol_reciente = ind["vol_reciente"]
    vol_mediana_largo = ind["vol_mediana_largo"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    vol_floor = 0.7  # umbral fijo de filtro de volatilidad mínima relativa

    z_vals = z.to_numpy()
    vol_r = vol_reciente.to_numpy()
    vol_m = vol_mediana_largo.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        vr = vol_r[i]
        vm = vol_m[i]

        if np.isnan(zv):
            if posicion != 0:
                barras_en_pos += 1
            continue

        vol_ok = (not np.isnan(vr)) and (not np.isnan(vm)) and (vm > 0) and (vr > vol_floor * vm)

        if posicion == 0:
            if vol_ok and zv < -z_entrada:
                e_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok and zv > z_entrada:
                e_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zv) < z_salida or barras_en_pos >= hold_max:
                s_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zv) < z_salida or barras_en_pos >= hold_max:
                s_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(e_largo, index=idx)
    salidas_largo = pd.Series(s_largo, index=idx)
    entradas_corto = pd.Series(e_corto, index=idx)
    salidas_corto = pd.Series(s_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto