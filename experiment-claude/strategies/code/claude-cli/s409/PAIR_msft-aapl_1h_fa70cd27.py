import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 4.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "deriva_max": (0.1, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, deriva_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    sma = ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - sma) / std

    medio = max(int(round(ventana / 2)), 1)
    sma_prev = sma.shift(medio)
    cambio_rel_sma = (sma - sma_prev).abs() / sma_prev.abs()

    umbral_deriva = deriva_max * (std / sma.abs())

    media_plana = cambio_rel_sma < umbral_deriva

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["cambio_rel_sma"] = cambio_rel_sma
    out["umbral_deriva"] = umbral_deriva
    out["media_plana"] = media_plana

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, deriva_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, deriva_max, hold_max)

    z = ind["z"]
    z_prev = z.shift(1)
    media_plana = ind["media_plana"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Señales de entrada crudas (antes de resolver exclusividad con estado)
    cruce_bajista = z_prev >= -z_entrada
    entrada_largo_raw = (z < -z_entrada) & media_plana & cruce_bajista

    cruce_alcista = z_prev <= z_entrada
    entrada_corto_raw = (z > z_entrada) & media_plana & cruce_alcista

    entrada_largo_raw = entrada_largo_raw.fillna(False)
    entrada_corto_raw = entrada_corto_raw.fillna(False)

    valid = z.notna() & z_prev.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    media_plana_vals = media_plana.values
    entrada_largo_vals = entrada_largo_raw.values
    entrada_corto_vals = entrada_corto_raw.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        es_valido = valid_vals[i] and not (isinstance(zi, float) and math.isnan(zi))

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if es_valido:
                if zi > -z_salida:
                    salir = True
                elif zi < -3 * z_entrada:
                    salir = True
            if not media_plana_vals[i]:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if es_valido:
                if zi < z_salida:
                    salir = True
                elif zi > 3 * z_entrada:
                    salir = True
            if not media_plana_vals[i]:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if es_valido and entrada_largo_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif es_valido and entrada_corto_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto