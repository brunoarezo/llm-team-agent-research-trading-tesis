import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _zscore(df_a, df_b, lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno acumulado en log de lookback barras, cerradas
    r_a = np.log(close_a / close_a.shift(lookback))
    # usdcad cotiza con el dólar delante: invertimos el signo para alinear
    # la dirección de riesgo-materia-prima con audusd
    r_b_inv = -np.log(close_b / close_b.shift(lookback))

    diff = r_a - r_b_inv
    media = diff.rolling(lookback).mean()
    desv = diff.rolling(lookback).std()
    z = (diff - media) / desv.replace(0, np.nan)

    return r_a, r_b_inv, diff, media, desv, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    r_a, r_b_inv, diff, media, desv, z = _zscore(df_a, df_b, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = r_a
    out["ret_b_invertido"] = r_b_inv
    out["diff"] = diff
    out["diff_media"] = media
    out["diff_desv"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    _, _, _, _, _, z = _zscore(df_a, df_b, lookback)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            cruzo_cero = zi >= 0
            cerca_de_cero = abs(zi) < z_exit
            if cruzo_cero or cerca_de_cero or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            cruzo_cero = zi <= 0
            cerca_de_cero = abs(zi) < z_exit
            if cruzo_cero or cerca_de_cero or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto