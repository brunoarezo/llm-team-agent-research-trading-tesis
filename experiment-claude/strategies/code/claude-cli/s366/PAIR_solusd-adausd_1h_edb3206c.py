import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv

    # Percentil 25 expandido de la desviación típica, usando solo información
    # pasada (expanding, sin center ni shift negativo).
    desv_p25_exp = desv.expanding(min_periods=ventana).quantile(0.25)

    dispersion_ok = desv > desv_p25_exp

    return ratio, media, desv, z, desv_p25_exp, dispersion_ok


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ratio, media, desv, z, desv_p25_exp, dispersion_ok = _compute(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["z"] = z
    out["desv_p25_expandido"] = desv_p25_exp
    out["dispersion_ok"] = dispersion_ok
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ratio, media, desv, z, desv_p25_exp, dispersion_ok = _compute(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    disp_ok_vals = dispersion_ok.fillna(False).to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        disp_i = disp_ok_vals[i]
        valido = not np.isnan(zi) and disp_i

        if posicion == 0:
            if valido and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            reverted = (not np.isnan(zi)) and abs(zi) < umbral_salida
            vencido = barras_en_pos >= hold_max
            if reverted or vencido:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            reverted = (not np.isnan(zi)) and abs(zi) < umbral_salida
            vencido = barras_en_pos >= hold_max
            if reverted or vencido:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto