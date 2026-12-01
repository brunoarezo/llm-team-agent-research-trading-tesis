import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (5, 40, "int"),
    "ventana_stats": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "max_barras": (5, 60, "int"),
    "percentil_vol_max": (0.80, 0.98, "float"),
}


def _spread_z(df_a, df_b, ventana, ventana_stats):
    log_close_a = np.log(df_a["close"])
    log_close_b = np.log(df_b["close"])

    r_eu = log_close_a - log_close_a.shift(ventana)
    r_uc = log_close_b - log_close_b.shift(ventana)

    spread = r_eu + r_uc

    media = spread.rolling(window=ventana_stats, min_periods=ventana_stats).mean()
    desv = spread.rolling(window=ventana_stats, min_periods=ventana_stats).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    return r_eu, r_uc, spread, media, desv, z


def indicators(df_a, df_b, ventana, ventana_stats, umbral_z, max_barras, percentil_vol_max):
    r_eu, r_uc, spread, media, desv, z = _spread_z(df_a, df_b, ventana, ventana_stats)

    # Percentil histórico (expansivo, solo con información pasada) de la
    # desviación típica del spread: filtro de régimen para evitar operar
    # durante un shock de dólar en el que la volatilidad del spread se
    # dispara.
    vol_percentil = desv.expanding(min_periods=ventana_stats).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    df = pd.DataFrame(index=df_a.index)
    df["r_eu"] = r_eu
    df["r_uc"] = r_uc
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["vol_percentil"] = vol_percentil
    df["umbral_z"] = umbral_z
    df["percentil_vol_max"] = percentil_vol_max

    return df


def generate_signals(df_a, df_b, ventana, ventana_stats, umbral_z, max_barras, percentil_vol_max):
    df = indicators(df_a, df_b, ventana, ventana_stats, umbral_z, max_barras, percentil_vol_max)

    z = df["z"]
    vol_percentil = df["vol_percentil"]

    valido = z.notna() & vol_percentil.notna()
    regimen_ok = valido & (vol_percentil <= percentil_vol_max)

    z_prev = z.shift(1)

    # Entrada: spread caro/barato en exceso, dentro de un régimen de
    # volatilidad "normal" (no en el decil superior histórico).
    entradas_corto = regimen_ok & (z > umbral_z)   # spread caro -> vender spread
    entradas_largo = regimen_ok & (z < -umbral_z)  # spread barato -> comprar spread

    # Salida por cruce de cero: el z-score cambia de signo respecto de la
    # barra anterior.
    cruce_a_favor_desde_positivo = valido & z_prev.notna() & (z_prev > 0) & (z <= 0)
    cruce_a_favor_desde_negativo = valido & z_prev.notna() & (z_prev < 0) & (z >= 0)

    n = len(df)
    idx = df.index

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)
    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)

    ent_l = entradas_largo.to_numpy()
    ent_c = entradas_corto.to_numpy()
    sal_l_cero = cruce_a_favor_desde_negativo.to_numpy()
    sal_c_cero = cruce_a_favor_desde_positivo.to_numpy()

    out_ent_l = np.zeros(n, dtype=bool)
    out_ent_c = np.zeros(n, dtype=bool)
    out_sal_l = np.zeros(n, dtype=bool)
    out_sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sal_l_cero[i] or barras_en_pos >= max_barras:
                out_sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if sal_c_cero[i] or barras_en_pos >= max_barras:
                out_sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if ent_l[i]:
                out_ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif ent_c[i]:
                out_ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_final = pd.Series(out_ent_l, index=idx)
    entradas_corto_final = pd.Series(out_ent_c, index=idx)
    salidas_largo = pd.Series(out_sal_l, index=idx)
    salidas_corto = pd.Series(out_sal_c, index=idx)

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto