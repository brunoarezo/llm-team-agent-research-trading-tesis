import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (5, 60, "int"),          # W: ventana del retorno relativo (barras 4h)
    "ventana_z": (20, 200, "int"),      # W2: ventana de media/desviacion del spread
    "umbral_entrada": (1.0, 3.0, "float"),   # z_in
    "umbral_salida": (0.0, 1.5, "float"),    # z_out
    "hold_max": (5, 80, "int"),         # barras maximas en la operacion
}


def indicators(df_a, df_b, ventana, ventana_z, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno relativo respecto a hace `ventana` barras (causal: usa datos pasados)
    ret_a = np.log(close_a / close_a.shift(ventana))
    ret_b = np.log(close_b / close_b.shift(ventana))

    spread = ret_a - ret_b
    media_spread = spread.rolling(window=ventana_z).mean()
    std_spread = spread.rolling(window=ventana_z).std()
    z = (spread - media_spread) / std_spread

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "spread": spread,
            "media_spread": media_spread,
            "std_spread": std_spread,
            "z": z,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, ventana_z, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_z, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.values
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -umbral_entrada:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif zi > umbral_entrada:
                entradas_corto[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if zi > -umbral_salida or bars_held >= hold_max:
                    salidas_largo[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if zi < umbral_salida or bars_held >= hold_max:
                    salidas_corto[i] = True
                    position = 0
                    bars_held = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )