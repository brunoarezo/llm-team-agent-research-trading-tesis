import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / std

    is_first_bar = pd.Series(False, index=idx)
    dias = pd.Series(idx.date, index=idx)
    is_first_bar[:] = dias.ne(dias.shift(1))
    is_first_bar.iloc[0] = True

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
            "is_first_bar": is_first_bar,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    is_first_bar = ind["is_first_bar"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    first_bar_vals = is_first_bar.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)
        primer_barra = bool(first_bar_vals[i])

        if posicion != 0:
            barras_en_pos += 1

        if posicion == 1:
            salir = (valido and abs(zi) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            salir = (valido and abs(zi) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and valido and not primer_barra:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto