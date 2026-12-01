import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "mov_n": (2, 20, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_z, z_entrada, z_salida, mov_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(n_z).mean()
    desv = s.rolling(n_z).std()
    z = (s - media) / desv

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))
    ret_comun = (ret_a + ret_b) / 2.0

    mismo_signo = (np.sign(ret_a) == np.sign(ret_b))
    mov_dolar_n = ret_comun.rolling(mov_n).sum()
    mismo_signo_n = mismo_signo.rolling(mov_n).sum() >= mov_n
    desv_ret = ret_comun.rolling(n_z).std()

    dolar_comun = mismo_signo_n & (mov_dolar_n.abs() > (desv_ret * np.sqrt(mov_n)))

    df = pd.DataFrame({
        "s": s,
        "media": media,
        "desv": desv,
        "z": z,
        "ret_a": ret_a,
        "ret_b": ret_b,
        "ret_comun": ret_comun,
        "mov_dolar_n": mov_dolar_n,
        "dolar_comun": dolar_comun,
    }, index=df_a.index)

    return df


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, mov_n, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, mov_n, hold_max)
    z = ind["z"]
    dolar_comun = ind["dolar_comun"].fillna(False)

    valido = z.notna()

    entradas_largo = valido & dolar_comun & (z < -z_entrada)
    entradas_corto = valido & dolar_comun & (z > z_entrada)

    # excluyentes por construcción (z no puede ser simultáneamente < -umbral y > umbral)

    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_stop = z_entrada + 1.0

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    entl = entradas_largo.values
    entc = entradas_corto.values
    idx = df_a.index

    sal_largo = np.zeros(len(idx), dtype=bool)
    sal_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        if en_largo:
            barras_en_pos += 1
            if np.isnan(zi):
                pass
            elif abs(zi) < z_salida or barras_en_pos >= hold_max or zi < -z_stop:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if np.isnan(zi):
                pass
            elif abs(zi) < z_salida or barras_en_pos >= hold_max or zi > z_stop:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entl[i]:
                en_largo = True
                barras_en_pos = 0
            elif entc[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_largo, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto