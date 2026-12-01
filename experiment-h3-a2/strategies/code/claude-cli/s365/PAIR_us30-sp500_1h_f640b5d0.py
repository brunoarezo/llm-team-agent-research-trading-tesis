import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _calcular_z(df_a, df_b, ventana):
    comunes = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[comunes, "close"]
    close_b = df_b.loc[comunes, "close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desviacion = r.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (r - media) / desviacion

    out = pd.DataFrame(index=comunes)
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    return _calcular_z(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = _calcular_z(df_a, df_b, ventana)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zv = z_vals[i]
        zpv = z_prev_vals[i]

        if np.isnan(zv) or np.isnan(zpv):
            continue

        if posicion == 0:
            # cruce hacia abajo de -umbral_entrada => spread barato => largo
            if zpv >= -umbral_entrada and zv < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            # cruce hacia arriba de +umbral_entrada => spread caro => corto
            elif zpv <= umbral_entrada and zv > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zv) < umbral_salida or abs(zv) > umbral_stop or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zv) < umbral_salida or abs(zv) > umbral_stop or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto