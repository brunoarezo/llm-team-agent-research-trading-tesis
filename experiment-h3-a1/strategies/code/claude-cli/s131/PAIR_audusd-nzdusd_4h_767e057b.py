import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada_z": (1.2, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "max_barras_hold": (10, 80, "int"),
    "umbral_pendiente": (0.005, 0.05, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, max_barras_hold, umbral_pendiente):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv.replace(0.0, np.nan)

    mitad = max(int(ventana // 2), 1)
    media_pasada = media.shift(mitad)
    pendiente = (media / media_pasada) - 1.0
    pendiente = pendiente.abs()

    plano = pendiente < umbral_pendiente

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["pendiente_abs"] = pendiente
    out["plano"] = plano

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, max_barras_hold, umbral_pendiente):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, max_barras_hold, umbral_pendiente)

    z = ind["z"]
    plano = ind["plano"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valores = z.to_numpy()
    plano_valores = plano.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_valores[i]
        plani = plano_valores[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if plani and zi < -umbral_entrada_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif plani and zi > umbral_entrada_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida_z or barras_en_posicion >= max_barras_hold:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida_z or barras_en_posicion >= max_barras_hold:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto