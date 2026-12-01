import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (10, 60, "int"),
    "ventana_larga": (60, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b_inv = -np.log(df_b["close"])
    return log_a - log_b_inv


def indicators(df_a, df_b, ventana_z, ventana_larga, umbral_z, umbral_salida, hold_max):
    spread = _spread(df_a, df_b)

    media_larga = spread.rolling(ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = spread.rolling(ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media_larga) / desv_larga.replace(0, np.nan)

    vol_realizada = spread.rolling(ventana_z, min_periods=ventana_z).std()
    vol_mediana = vol_realizada.rolling(ventana_larga, min_periods=ventana_larga).median()
    vol_ratio = vol_realizada / vol_mediana.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, ventana_z, ventana_larga, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, ventana_larga, umbral_z, umbral_salida, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    n = len(df_a)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    condicion_vol_ok = np.zeros(n, dtype=bool)
    for i in range(n):
        v = vol_vals[i]
        condicion_vol_ok[i] = (not np.isnan(v)) and (v <= 2.0)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -umbral_z and condicion_vol_ok[i]:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z and condicion_vol_ok[i]:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi < umbral_salida or barras_en_pos >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=index)
    salidas_largo = pd.Series(sal_l, index=index)
    entradas_corto = pd.Series(ent_c, index=index)
    salidas_corto = pd.Series(sal_c, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto