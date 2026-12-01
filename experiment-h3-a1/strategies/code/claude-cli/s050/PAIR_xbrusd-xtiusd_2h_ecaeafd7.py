import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "factor_vol": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, factor_vol, umbral_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    vol_a = df_a.loc[idx, "volume"]
    vol_b = df_b.loc[idx, "volume"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - media) / desviacion.replace(0, np.nan)

    vol_media_a = vol_a.rolling(window=20, min_periods=20).mean()
    vol_media_b = vol_b.rolling(window=20, min_periods=20).mean()
    ratio_vol_a = vol_a / vol_media_a.replace(0, np.nan)
    ratio_vol_b = vol_b / vol_media_b.replace(0, np.nan)

    pico_solo_a = (ratio_vol_a > factor_vol) & (ratio_vol_b <= factor_vol)
    pico_solo_b = (ratio_vol_b > factor_vol) & (ratio_vol_a <= factor_vol)
    asimetria = (pico_solo_a | pico_solo_b).fillna(False)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["ratio_vol_a"] = ratio_vol_a
    out["ratio_vol_b"] = ratio_vol_b
    out["asimetria"] = asimetria
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, factor_vol, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, factor_vol, umbral_salida, max_barras)
    idx = ind.index

    z = ind["zscore"].values
    asim = ind["asimetria"].values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z[i]
        ai = asim[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if ai and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif ai and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = barras_en_posicion >= max_barras

            if posicion == 1 and zi > -umbral_salida:
                salir = True
            elif posicion == -1 and zi < umbral_salida:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto