import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.2, 1.5, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _session_mask(index):
    horas = index.hour
    return (horas >= 12) & (horas <= 16)


def indicators(df_a, df_b, n_z, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=n_z, min_periods=n_z).mean()
    desv = s.rolling(window=n_z, min_periods=n_z).std()
    z = (s - media) / desv

    vol_floor = 0.6
    mediana_desv = desv.rolling(window=1000, min_periods=n_z).median()
    filtro_vol = desv > (vol_floor * mediana_desv)

    en_sesion = pd.Series(_session_mask(s.index), index=s.index)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["mediana_desv"] = mediana_desv
    out["filtro_vol"] = filtro_vol
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, z_stop, hold_max)
    z = ind["z"]
    valido = ind["filtro_vol"] & ind["en_sesion"] & z.notna()

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valido_vals = valido.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = valido_vals[i]

        if posicion == 0:
            if not np.isnan(zi) and ok:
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
            salir = False
            if np.isnan(zi):
                salir = False
            else:
                if abs(zi) < z_out:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto