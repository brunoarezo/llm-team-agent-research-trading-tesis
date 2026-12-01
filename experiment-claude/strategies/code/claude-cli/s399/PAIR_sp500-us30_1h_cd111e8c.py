import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_ventana": (30, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (6, 80, "int"),
    "z_stop": (3.0, 6.0, "float"),
}


def _log_ratio_z(df_a, df_b, z_ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=z_ventana, min_periods=z_ventana).mean()
    desvio = log_ratio.rolling(window=z_ventana, min_periods=z_ventana).std()

    z = (log_ratio - media) / desvio

    desvio_mediana = desvio.rolling(window=500, min_periods=z_ventana).median()

    return log_ratio, media, desvio, z, desvio_mediana


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, z_stop):
    log_ratio, media, desvio, z, desvio_mediana = _log_ratio_z(df_a, df_b, z_ventana)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["desvio_mediana"] = desvio_mediana
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, z_stop):
    log_ratio, media, desvio, z, desvio_mediana = _log_ratio_z(df_a, df_b, z_ventana)
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    vol_min_pct = 0.3  # umbral fijo interno: desvio no por debajo del 30% de su mediana histórica

    z_vals = z.to_numpy()
    desvio_vals = desvio.to_numpy()
    desvio_mediana_vals = desvio_mediana.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = desvio_vals[i]
        dmi = desvio_mediana_vals[i]

        valido = (
            not np.isnan(zi)
            and not np.isnan(di)
            and not np.isnan(dmi)
            and dmi > 0
            and di >= vol_min_pct * dmi
        )

        if posicion == 0:
            if valido and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruzo_media = (not np.isnan(zi)) and zi >= -z_salida
            toco_stop = (not np.isnan(zi)) and zi < -z_stop
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_media or toco_stop or tiempo_agotado:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruzo_media = (not np.isnan(zi)) and zi <= z_salida
            toco_stop = (not np.isnan(zi)) and zi > z_stop
            tiempo_agotado = barras_en_pos >= hold_max
            if cruzo_media or toco_stop or tiempo_agotado:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto