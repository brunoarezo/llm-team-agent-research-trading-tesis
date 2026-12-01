import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_stop": (2.5, 6.0, "float"),
    "hold_max": (12, 240, "int"),
}


def _zscore(df_a, df_b, ventana):
    ratio = np.log(df_b["close"] / df_a["close"])
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / desvio.replace(0.0, np.nan)
    return ratio, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_z_stop, hold_max):
    ratio, media, desvio, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["ratio_log"] = ratio
    out["media_ratio"] = media
    out["desvio_ratio"] = desvio
    out["zscore"] = z
    out["umbral_z"] = umbral_z
    out["umbral_z_stop"] = umbral_z_stop
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_z_stop, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            z_prev = z_vals[i - 1] if i > 0 else np.nan

            salir = False
            if posicion == 1:
                if not np.isnan(z_prev) and z_prev < 0 and zi >= 0:
                    salir = True
                elif zi < -umbral_z_stop:
                    salir = True
                elif barras_en_pos >= hold_max:
                    salir = True
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if not np.isnan(z_prev) and z_prev > 0 and zi <= 0:
                    salir = True
                elif zi > umbral_z_stop:
                    salir = True
                elif barras_en_pos >= hold_max:
                    salir = True
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto