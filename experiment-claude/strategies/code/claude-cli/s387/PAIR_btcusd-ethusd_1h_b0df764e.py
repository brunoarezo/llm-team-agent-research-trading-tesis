import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 800, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "n_cruce": (2, 20, "int"),
    "hold_max": (6, 72, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, n_cruce, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    cruzo_abajo = (z < -z_in)
    cruzo_arriba = (z > z_in)

    # recien formado: cruzó el umbral en las ultimas n_cruce barras pero no antes
    estaba_abajo_antes = cruzo_abajo.shift(1).rolling(window=n_cruce, min_periods=1).max().fillna(0).astype(bool)
    estaba_arriba_antes = cruzo_arriba.shift(1).rolling(window=n_cruce, min_periods=1).max().fillna(0).astype(bool)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["cruzo_abajo"] = cruzo_abajo
    out["cruzo_arriba"] = cruzo_arriba
    out["reciente_abajo"] = estaba_abajo_antes
    out["reciente_arriba"] = estaba_arriba_antes

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, n_cruce, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, n_cruce, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    cruzo_abajo = ind["cruzo_abajo"].to_numpy()
    cruzo_arriba = ind["cruzo_arriba"].to_numpy()
    reciente_abajo = ind["reciente_abajo"].to_numpy()
    reciente_arriba = ind["reciente_arriba"].to_numpy()
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # señal cruda de disparo: cruce reciente y abrupto (no instalado desde hace rato)
    disparo_largo = cruzo_abajo & ~reciente_abajo
    disparo_corto = cruzo_arriba & ~reciente_arriba

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            if (valido and abs(zi) < z_out) or (barras_en_pos >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (valido and abs(zi) < z_out) or (barras_en_pos >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and valido:
            if disparo_largo[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif disparo_corto[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto