import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (12, 168, "int"),
}


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, z_len, z_in, z_out, hold_max):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)
    mean = r.rolling(window=z_len, min_periods=z_len).mean()
    std = r.rolling(window=z_len, min_periods=z_len).std()
    z = (r - mean) / std.replace(0.0, np.nan)

    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... domingo=6
    hour = pd.Series(idx.hour, index=idx)

    ventana_colateral_cerrado = (
        (dow == 5) | (dow == 6) | ((dow == 4) & (hour >= 20))
    )
    ventana_reapertura = (dow == 0) & (hour >= 8)

    out = pd.DataFrame(
        {
            "log_ratio": r,
            "media": mean,
            "desviacion": std,
            "z_score": z,
            "ventana_colateral_cerrado": ventana_colateral_cerrado,
            "ventana_reapertura": ventana_reapertura,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, hold_max):
    idx = _common_index(df_a, df_b)
    ind = indicators(df_a, df_b, z_len, z_in, z_out, hold_max)

    z = ind["z_score"]
    filtro = ind["ventana_colateral_cerrado"]
    reapertura = ind["ventana_reapertura"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()
    reapertura_vals = reapertura.to_numpy()

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    entradas_corto_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zv = z_vals[i]
        valido = not np.isnan(zv)

        if posicion != 0:
            barras_en_pos += 1
            salir = False

            if valido:
                if posicion == 1 and zv >= -z_out:
                    salir = True
                elif posicion == -1 and zv <= z_out:
                    salir = True

            if not salir and reapertura_vals[i]:
                salir = True

            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and valido and filtro_vals[i]:
            if zv < -z_in:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv > z_in:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto