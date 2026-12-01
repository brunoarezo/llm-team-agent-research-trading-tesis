import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),     # barras para media/desv. del residuo (n)
    "umbral_z": (1.0, 3.0, "float"), # umbral en desviaciones tipicas
    "vol_n": (5, 60, "int"),         # barras para la volatilidad reciente del residuo
    "hold_bars": (4, 60, "int"),     # maximo de barras en posicion antes de forzar salida
}


def _residual(df_a, df_b):
    # Residuo de corto plazo entre las dos patas del yen: log(gbpjpy) - log(eurjpy)
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    r = np.log(close_a) - np.log(close_b)
    r.index = df_a.index
    return r


def indicators(df_a, df_b, ventana, umbral_z, vol_n, hold_bars):
    r = _residual(df_a, df_b)

    media = r.rolling(ventana, min_periods=ventana).mean()
    sigma = r.rolling(ventana, min_periods=ventana).std()
    sigma_valida = sigma.where(sigma > 0)
    z = (r - media) / sigma_valida

    # Volatilidad reciente del propio residuo (sobre sus variaciones, no su nivel)
    vol_residuo = r.diff().rolling(vol_n, min_periods=vol_n).std()
    # Referencia de regimen: mediana de esa volatilidad en las ultimas 200 barras
    vol_mediana = vol_residuo.rolling(200, min_periods=vol_n).median()

    out = pd.DataFrame(
        {
            "spread": r,
            "media": media,
            "sigma": sigma,
            "z": z,
            "vol_residuo": vol_residuo,
            "vol_mediana": vol_mediana,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_n, hold_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_n, hold_bars)

    r = ind["spread"]
    media = ind["media"]
    z = ind["z"]
    vol_residuo = ind["vol_residuo"]
    vol_mediana = ind["vol_mediana"]

    # Condiciones de entrada: dislocacion (z extremo) en momento de actividad
    # (volatilidad reciente del residuo por encima de su mediana de 200 barras)
    activo = (vol_residuo > vol_mediana).fillna(False)
    spread_barato = (z < -umbral_z).fillna(False) & activo
    spread_caro = (z > umbral_z).fillna(False) & activo

    media_valida = media.notna()

    idx = r.index
    n = len(idx)

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    r_vals = r.to_numpy()
    media_vals = media.to_numpy()
    media_ok = media_valida.to_numpy()
    barato_vals = spread_barato.to_numpy()
    caro_vals = spread_caro.to_numpy()

    for i in range(n):
        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto[i] = True
        else:
            barras_en_posicion += 1
            if posicion == 1:
                cruce = bool(media_ok[i] and r_vals[i] >= media_vals[i])
                if cruce or barras_en_posicion >= hold_bars:
                    salidas_largo[i] = True
                    posicion = 0
            elif posicion == -1:
                cruce = bool(media_ok[i] and r_vals[i] <= media_vals[i])
                if cruce or barras_en_posicion >= hold_bars:
                    salidas_corto[i] = True
                    posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto