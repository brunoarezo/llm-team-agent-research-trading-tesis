import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "slope_max": (0.0005, 0.01, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, slope_max, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0.0, np.nan)

    # Pendiente de la media (normalizada por ventana) para detectar deriva estructural
    pendiente = media.diff(ventana) / ventana
    media_plana = pendiente.abs() < slope_max

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente"] = pendiente
    out["media_plana"] = media_plana
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, slope_max, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, slope_max, hold_max)

    # Usar solo información de la barra cerrada anterior
    z_prev = ind["z"].shift(1)
    media_plana_prev = ind["media_plana"].shift(1)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z_prev.to_numpy()
    plana_vals = media_plana_prev.to_numpy(dtype=object)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z_i = z_vals[i]
        plana_i = plana_vals[i]

        if np.isnan(z_i) or plana_i is None or (isinstance(plana_i, float) and np.isnan(plana_i)):
            valido = False
        else:
            valido = True

        if posicion == 0:
            if valido and bool(plana_i) and z_i < -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and bool(plana_i) and z_i > umbral_z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if (valido and abs(z_i) < umbral_z_salida) or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and abs(z_i) < umbral_z_salida) or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto