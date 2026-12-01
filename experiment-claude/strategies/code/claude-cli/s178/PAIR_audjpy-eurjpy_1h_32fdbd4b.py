import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hora_ini": (0, 23, "int"),
    "ventana_horas": (2, 12, "int"),
    "hold_max": (5, 60, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def indicators(df_a, df_b, ventana, umbral_z, hora_ini, ventana_horas, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)

    horas = pd.Series(log_ratio.index.hour, index=log_ratio.index)
    hora_fin = (hora_ini + ventana_horas) % 24
    if hora_ini <= hora_fin:
        en_franja = (horas >= hora_ini) & (horas < hora_fin)
    else:
        # la franja cruza medianoche
        en_franja = (horas >= hora_ini) | (horas < hora_fin)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["en_franja"] = en_franja
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hora_ini, ventana_horas, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, hora_ini, ventana_horas, hold_max)
    zscore = ind["zscore"]
    en_franja = ind["en_franja"]

    idx = zscore.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    franja_vals = en_franja.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        valido = not math.isnan(z) if z is not None else False
        valido = valido and not (isinstance(z, float) and np.isnan(z))

        if posicion == 0:
            if valido and franja_vals[i]:
                if z < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruzo_media = valido and (
                (posicion == 1 and z >= 0.0) or (posicion == -1 and z <= 0.0)
            )
            expiro = barras_en_pos >= hold_max

            if cruzo_media or expiro:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto