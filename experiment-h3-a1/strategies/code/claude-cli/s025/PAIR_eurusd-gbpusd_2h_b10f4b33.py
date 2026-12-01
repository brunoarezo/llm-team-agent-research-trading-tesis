import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "max_barras": (40, 150, "int"),
}

_VOL_CORTA_VENTANA = 20
_VOL_LARGA_VENTANA = 3000  # aprox. un año en barras de 2h (FX ~24/5)
_RATIO_VOL_MAX = 2.0


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    sigma_segura = sigma.replace(0.0, np.nan)
    z = (spread - media) / sigma_segura

    vol_corta = spread.rolling(window=_VOL_CORTA_VENTANA, min_periods=_VOL_CORTA_VENTANA).std()
    min_periods_larga = min(_VOL_LARGA_VENTANA, max(_VOL_CORTA_VENTANA * 5, ventana * 5))
    vol_larga_media = vol_corta.rolling(window=_VOL_LARGA_VENTANA, min_periods=min_periods_larga).mean()
    ratio_vol = vol_corta / vol_larga_media.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_corta"] = vol_corta
    out["vol_larga_media"] = vol_larga_media
    out["ratio_vol"] = ratio_vol
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras)
    z = ind["z"]
    ratio_vol = ind["ratio_vol"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    ratio_vals = ratio_vol.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ri = ratio_vals[i]

        z_valido = not np.isnan(zi)
        regimen_ok = (not np.isnan(ri)) and (ri <= _RATIO_VOL_MAX)

        if posicion == 0:
            if z_valido and regimen_ok and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif z_valido and regimen_ok and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                salir = z_valido and (abs(zi) < umbral_salida or abs(zi) > umbral_stop)
                salir = salir or (barras_en_pos >= max_barras)
                if salir:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                salir = z_valido and (abs(zi) < umbral_salida or abs(zi) > umbral_stop)
                salir = salir or (barras_en_pos >= max_barras)
                if salir:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto