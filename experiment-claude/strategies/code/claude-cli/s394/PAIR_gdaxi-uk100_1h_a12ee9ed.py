import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_anclaje": (20, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "fraccion_actividad": (0.2, 0.9, "float"),
    "hold_max": (4, 30, "int"),
}


def _preparar(df_a, df_b, ventana_anclaje, fraccion_actividad):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r = np.log(a["close"]) - np.log(b["close"])
    media = r.rolling(ventana_anclaje).mean()
    desvio = r.rolling(ventana_anclaje).std()
    z = (r - media) / desvio
    z_lag = z.shift(1)

    vol_a_lag = a["volume"].shift(1)
    vol_b_lag = b["volume"].shift(1)
    vol_a_med = a["volume"].rolling(ventana_anclaje).median().shift(1)
    vol_b_med = b["volume"].rolling(ventana_anclaje).median().shift(1)

    activo_a = vol_a_lag >= (fraccion_actividad * vol_a_med)
    activo_b = vol_b_lag >= (fraccion_actividad * vol_b_med)
    activo = (activo_a & activo_b).fillna(False)

    out = pd.DataFrame(
        {
            "r": r,
            "media": media,
            "desvio": desvio,
            "z": z,
            "z_lag": z_lag,
            "vol_a_lag": vol_a_lag,
            "vol_b_lag": vol_b_lag,
            "vol_a_med": vol_a_med,
            "vol_b_med": vol_b_med,
            "activo": activo,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana_anclaje, umbral_z, umbral_salida, fraccion_actividad, hold_max):
    datos = _preparar(df_a, df_b, ventana_anclaje, fraccion_actividad)
    return datos


def generate_signals(df_a, df_b, ventana_anclaje, umbral_z, umbral_salida, fraccion_actividad, hold_max):
    datos = _preparar(df_a, df_b, ventana_anclaje, fraccion_actividad)
    idx = datos.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_lag = datos["z_lag"]
    activo = datos["activo"]

    estado = 0  # 0 = plano, 1 = largo spread (comprar A, vender B), -1 = corto spread
    barras_en_posicion = 0

    z_vals = z_lag.to_numpy()
    act_vals = activo.to_numpy()

    for i in range(len(idx)):
        za = z_vals[i]
        act = act_vals[i]

        if math.isnan(za):
            continue

        if estado == 0:
            if act and za < -umbral_z:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif act and za > umbral_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            condicion_salida = (abs(za) < umbral_salida) or (barras_en_posicion >= hold_max)
            if condicion_salida:
                if estado == 1:
                    salidas_largo.iloc[i] = True
                elif estado == -1:
                    salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto