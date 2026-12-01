import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_largo": (60, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _compute_core(df_a, df_b, n_media, n_largo):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    media = s.rolling(n_media, min_periods=n_media).mean()
    desv = s.rolling(n_media, min_periods=n_media).std()
    z = (s - media) / desv

    mediana_vol = desv.rolling(n_largo, min_periods=n_largo).median()

    return s, media, desv, z, mediana_vol


def indicators(df_a, df_b, n_media, n_largo, z_entrada, z_salida, hold_max):
    s, media, desv, z, mediana_vol = _compute_core(df_a, df_b, n_media, n_largo)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["mediana_vol_largo"] = mediana_vol
    return out


def generate_signals(df_a, df_b, n_media, n_largo, z_entrada, z_salida, hold_max):
    mult_vol = 1.5

    s, media, desv, z, mediana_vol = _compute_core(df_a, df_b, n_media, n_largo)

    vol_ok = desv < (mult_vol * mediana_vol)

    valido = z.notna() & mediana_vol.notna() & vol_ok

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    abs_z = z.abs()

    idx = df_a.index
    n = len(idx)

    largo_sig = np.zeros(n, dtype=bool)
    corto_sig = np.zeros(n, dtype=bool)
    salida_largo_sig = np.zeros(n, dtype=bool)
    salida_corto_sig = np.zeros(n, dtype=bool)

    el = entradas_largo.to_numpy()
    ec = entradas_corto.to_numpy()
    az = abs_z.to_numpy()
    zv = z.to_numpy()

    z_stop = z_entrada * 2.0

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if el[i]:
                posicion = 1
                barras_en_pos = 0
                largo_sig[i] = True
            elif ec[i]:
                posicion = -1
                barras_en_pos = 0
                corto_sig[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            z_actual = zv[i]
            salir = False
            if not np.isnan(z_actual):
                if abs(z_actual) < z_salida:
                    salir = True
                elif abs(z_actual) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salida_largo_sig[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            z_actual = zv[i]
            salir = False
            if not np.isnan(z_actual):
                if abs(z_actual) < z_salida:
                    salir = True
                elif abs(z_actual) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                salida_corto_sig[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(largo_sig, index=idx)
    salidas_largo = pd.Series(salida_largo_sig, index=idx)
    entradas_corto = pd.Series(corto_sig, index=idx)
    salidas_corto = pd.Series(salida_corto_sig, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto