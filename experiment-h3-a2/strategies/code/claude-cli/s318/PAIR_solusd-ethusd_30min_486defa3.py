import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ventana_vol_min": (100, 500, "int"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv
    return r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_vol_min, hold_max):
    r, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    desv_mediana = desv.rolling(window=ventana_vol_min, min_periods=ventana_vol_min).median()
    vol_suficiente = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["zscore"] = z
    out["desv_mediana"] = desv_mediana
    out["vol_suficiente"] = vol_suficiente
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ventana_vol_min, hold_max)
    z = ind["zscore"]
    vol_ok = ind["vol_suficiente"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto