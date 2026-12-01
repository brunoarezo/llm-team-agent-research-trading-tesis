import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (4, 20, "int"),
    "norm_len": (80, 450, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "frac_rapida": (0.4, 0.95, "float"),
    "umbral_salida": (0.0, 0.8, "float"),
}


def _residuo(df_a, df_b, ventana):
    ret_a = np.log(df_a["close"]) - np.log(df_a["close"].shift(ventana))
    ret_b = np.log(df_b["close"]) - np.log(df_b["close"].shift(ventana))
    d = ret_a - ret_b
    return d


def _velocidad_rapida(d, ventana, frac_rapida):
    # fracción del movimiento de d acumulada en la última barra (proxy de rapidez
    # del flujo dentro de la ventana corta de la dislocación): si la ventana es
    # de 'ventana' barras, exigimos que al menos frac_rapida de |d| se explique
    # por el cambio de d en la última barra respecto a 'ventana - 1' barras atrás.
    d_prev = d.shift(1)
    delta_1 = d - d_prev
    frac = delta_1.abs() / d.abs().replace(0, np.nan)
    return frac.fillna(0.0) >= frac_rapida


def indicators(df_a, df_b, ventana, norm_len, umbral_z, frac_rapida, umbral_salida):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    d = _residuo(a, b, ventana)
    std_d = d.rolling(norm_len).std()
    z = d / std_d.replace(0, np.nan)

    frac_mov = (d - d.shift(1)).abs() / d.abs().replace(0, np.nan)
    frac_mov = frac_mov.fillna(0.0)
    es_rapida = frac_mov >= frac_rapida

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["std_d"] = std_d
    out["z"] = z
    out["frac_mov"] = frac_mov
    out["es_rapida"] = es_rapida
    return out


def generate_signals(df_a, df_b, ventana, norm_len, umbral_z, frac_rapida, umbral_salida):
    ind = indicators(df_a, df_b, ventana, norm_len, umbral_z, frac_rapida, umbral_salida)

    z = ind["z"]
    es_rapida = ind["es_rapida"]

    z_valido = z.notna()

    barato = (z < -umbral_z) & es_rapida & z_valido
    caro = (z > umbral_z) & es_rapida & z_valido

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    salidas_largo = (z >= -umbral_salida) & z_valido
    salidas_corto = (z <= umbral_salida) & z_valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Asegurar exclusividad estricta entre las cuatro señales en la misma barra
    solape_entrada = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solape_entrada
    entradas_corto = entradas_corto & ~solape_entrada

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto