import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_win": (5, 60, "int"),
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _residuo(df_a, df_b, n_win):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r_a = close_a / close_a.shift(n_win) - 1.0
    r_b = close_b / close_b.shift(n_win) - 1.0
    # r_c es el retorno acumulado del "dolar canadiense" = -1 * retorno de usdcad
    r_c = -1.0 * r_b

    s = r_a - r_c
    return idx, s


def indicators(df_a, df_b, n_win, n_z, z_in, hold_max):
    idx, s = _residuo(df_a, df_b, n_win)

    media = s.rolling(window=n_z, min_periods=n_z).mean()
    desv = s.rolling(window=n_z, min_periods=n_z).std()

    z = (s - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media_s"] = media
    out["desv_s"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_win, n_z, z_in, hold_max):
    ind = indicators(df_a, df_b, n_win, n_z, z_in, hold_max)
    idx = ind.index
    z = ind["z"]

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato valido: no se puede evaluar entrada ni cruce de cero
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo_arr[i] = True
                    else:
                        salidas_corto_arr[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if posicion == 0:
            if zi < -z_in:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_cero = False
            if not np.isnan(z_prev):
                if posicion == 1 and (z_prev < 0.0) and (zi >= 0.0):
                    cruce_cero = True
                elif posicion == -1 and (z_prev > 0.0) and (zi <= 0.0):
                    cruce_cero = True

            salir_por_tiempo = barras_en_pos >= hold_max

            if cruce_cero or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = entradas_largo_arr
    salidas_largo[:] = salidas_largo_arr
    entradas_corto[:] = entradas_corto_arr
    salidas_corto[:] = salidas_corto_arr

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto