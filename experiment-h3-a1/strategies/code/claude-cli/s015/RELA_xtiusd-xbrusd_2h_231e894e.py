import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_actividad": (1.2, 3.0, "float"),
    "salida_z": (0.2, 1.2, "float"),
    "barras_maximas": (4, 24, "int"),
}


def _spread_y_actividad(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(ventana, min_periods=ventana).std()
    desviacion = (spread - media_spread) / std_spread.replace(0, np.nan)

    vol_tics_a = df_a["volume"]
    vol_tics_b = df_b["volume"]

    media_vol_a = vol_tics_a.rolling(ventana, min_periods=ventana).mean()
    media_vol_b = vol_tics_b.rolling(ventana, min_periods=ventana).mean()

    ratio_a = vol_tics_a / media_vol_a.replace(0, np.nan)
    ratio_b = vol_tics_b / media_vol_b.replace(0, np.nan)

    actividad = ratio_a / ratio_b.replace(0, np.nan)

    return spread, media_spread, std_spread, desviacion, actividad


def indicators(df_a, df_b, ventana, umbral_z, umbral_actividad, salida_z, barras_maximas):
    spread, media_spread, std_spread, desviacion, actividad = _spread_y_actividad(
        df_a, df_b, ventana
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["desviacion"] = desviacion
    out["actividad"] = actividad
    out["umbral_z"] = umbral_z
    out["umbral_actividad"] = umbral_actividad
    out["barato_activo"] = (desviacion < -umbral_z) & (actividad > umbral_actividad)
    out["caro_activo"] = (desviacion > umbral_z) & (actividad > umbral_actividad)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_actividad, salida_z, barras_maximas):
    spread, media_spread, std_spread, desviacion, actividad = _spread_y_actividad(
        df_a, df_b, ventana
    )

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_valores = desviacion.to_numpy()
    a_valores = actividad.to_numpy()

    umbral_invalidacion = 3.5

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        d = d_valores[i]
        a = a_valores[i]

        if math.isnan(d) or math.isnan(a):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            señal_barata = (d < -umbral_z) and (a > umbral_actividad)
            señal_cara = (d > umbral_z) and (a > umbral_actividad)

            if señal_barata and not señal_cara:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif señal_cara and not señal_barata:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion = abs(d) < salida_z
            tiempo_agotado = barras_en_posicion >= barras_maximas
            invalidado = abs(d) > umbral_invalidacion

            if posicion == 1 and (reversion or tiempo_agotado or invalidado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion or tiempo_agotado or invalidado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto