import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "max_hold": (5, 80, "int"),
}


def _residuo_y_zscore(df_a, df_b, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.reindex(idx)
    log_b = log_b.reindex(idx)

    residuo = log_a - log_b

    media = residuo.rolling(window=z_n, min_periods=z_n).mean().shift(1)
    desv = residuo.rolling(window=z_n, min_periods=z_n).std().shift(1)

    ventana_larga = z_n * 4
    desv_larga = residuo.rolling(window=ventana_larga, min_periods=ventana_larga).std().shift(1)

    residuo_prev = residuo.shift(1)
    z = (residuo_prev - media) / desv

    return residuo, media, desv, desv_larga, z


def indicators(df_a, df_b, z_n, z_entrada, z_salida, z_stop, max_hold):
    residuo, media, desv, desv_larga, z = _residuo_y_zscore(df_a, df_b, z_n)

    ratio_vol = desv / desv_larga

    out = pd.DataFrame(index=z.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["desv_larga"] = desv_larga
    out["ratio_vol"] = ratio_vol
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, z_stop, max_hold):
    min_vol_ratio = 0.5

    residuo, media, desv, desv_larga, z = _residuo_y_zscore(df_a, df_b, z_n)
    ratio_vol = desv / desv_larga

    valido = z.notna() & ratio_vol.notna()
    residuo_vivo = ratio_vol >= min_vol_ratio

    barato = valido & residuo_vivo & (z <= -z_entrada)
    caro = valido & residuo_vivo & (z >= z_entrada)

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    cerca_de_cero = z.abs() <= z_salida
    roto = z.abs() >= z_stop

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_abierto = 0

    idx = z.index
    for i in range(n):
        z_i = z.iloc[i]
        el_i = bool(entradas_largo.iloc[i])
        ec_i = bool(entradas_corto.iloc[i])

        if en_largo:
            barras_abierto += 1
            salir = False
            if pd.notna(z_i) and (cerca_de_cero.iloc[i] or roto.iloc[i]):
                salir = True
            if barras_abierto >= max_hold:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_abierto = 0

        elif en_corto:
            barras_abierto += 1
            salir = False
            if pd.notna(z_i) and (cerca_de_cero.iloc[i] or roto.iloc[i]):
                salir = True
            if barras_abierto >= max_hold:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_abierto = 0

        if not en_largo and not en_corto:
            if el_i:
                en_largo = True
                barras_abierto = 0
            elif ec_i:
                en_corto = True
                barras_abierto = 0

    entradas_largo = entradas_largo & ~salidas_largo & ~salidas_corto
    entradas_corto = entradas_corto & ~salidas_largo & ~salidas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto