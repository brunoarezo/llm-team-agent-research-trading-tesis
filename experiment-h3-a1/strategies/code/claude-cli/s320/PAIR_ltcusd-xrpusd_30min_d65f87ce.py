import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "percentil_disp": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_disp):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio

    z = z.shift(1)
    desvio_shift = desvio.shift(1)

    umbral_desvio = desvio_shift.rolling(
        window=ventana, min_periods=ventana
    ).quantile(percentil_disp / 100.0)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["z"] = z
    out["desvio_shift"] = desvio_shift
    out["umbral_desvio"] = umbral_desvio

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_disp):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_disp)

    z = ind["z"]
    disp_ok = ind["desvio_shift"] > ind["umbral_desvio"]

    valid = z.notna() & disp_ok.notna()

    entradas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_vals = z.to_numpy()
    disp_vals = disp_ok.to_numpy()
    valid_vals = valid.to_numpy()

    n = len(ind.index)
    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]
        dispi = disp_vals[i]

        if posicion == 0:
            if dispi and zi < -umbral_entrada:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif dispi and zi > umbral_entrada:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -umbral_salida or barras_en_posicion >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < umbral_salida or barras_en_posicion >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=ind.index)
    salidas_largo = pd.Series(sl, index=ind.index)
    entradas_corto = pd.Series(ec, index=ind.index)
    salidas_corto = pd.Series(sc, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto