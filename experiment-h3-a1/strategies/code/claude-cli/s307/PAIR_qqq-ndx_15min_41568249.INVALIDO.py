import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (2, 10, "int"),
    "vol_n": (8, 40, "int"),
    "ventana_cierre": (4, 16, "int"),
    "k": (1.0, 3.5, "float"),
    "salida_frac": (0.1, 0.8, "float"),
}


def _sesion_id(index):
    return pd.Series(index.date, index=index)


def _compute_e_sigma(df_a, df_b, ancla_n, vol_n):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    d = np.log(close_a) - np.log(close_b)
    d = d.sort_index()

    sesion = _sesion_id(d.index)

    # Ancla diaria: media de las primeras `ancla_n` barras de cada sesion,
    # calculada solo con barras ya vistas dentro de la sesion (expansion,
    # no la sesion completa), evitando asi mirar al futuro intradia.
    df = pd.DataFrame({"d": d, "sesion": sesion})
    df["barra_n"] = df.groupby("sesion").cumcount()  # 0-indexado dentro de la sesion

    # media acumulada de las primeras ancla_n barras, congelada una vez alcanzadas
    cum_sum = df.groupby("sesion")["d"].cumsum()
    cum_count = (df["barra_n"] + 1)
    ancla_en_progreso = cum_sum / cum_count

    # una vez pasadas las primeras ancla_n barras, el ancla queda fija en el
    # valor calculado con exactamente esas ancla_n barras.
    ancla_fija = df.groupby("sesion")["d"].transform(
        lambda s: s.iloc[:ancla_n].mean()
    )
    usar_fija = df["barra_n"] >= (ancla_n - 1)
    ancla = np.where(usar_fija, ancla_fija, ancla_en_progreso)
    ancla = pd.Series(ancla, index=df.index)

    e = df["d"] - ancla

    # sigma: desviacion tipica de las ultimas vol_n barras de e, solo con
    # datos pasados (rolling estandar, sin center).
    sigma = e.rolling(window=vol_n, min_periods=vol_n).std()

    # numero de barras que quedan en la sesion actual (incluyendo la actual)
    total_barras_sesion = df.groupby("sesion")["d"].transform("size")
    barras_restantes = total_barras_sesion - df["barra_n"]  # incluye la barra actual

    out = pd.DataFrame({
        "d": d,
        "ancla": ancla,
        "e": e,
        "sigma": sigma,
        "sesion": sesion,
        "barra_n": df["barra_n"],
        "total_barras_sesion": total_barras_sesion,
        "barras_restantes": barras_restantes,
    }, index=common_idx if isinstance(common_idx, pd.Index) else d.index)
    out = out.reindex(d.index)
    return out


def indicators(df_a, df_b, ancla_n, vol_n, ventana_cierre, k, salida_frac):
    info = _compute_e_sigma(df_a, df_b, ancla_n, vol_n)

    en_ventana_cierre = info["barras_restantes"] <= ventana_cierre
    ultima_barra_sesion = info["barras_restantes"] <= 1
    suficientes_barras = info["barras_restantes"] >= 2

    z = info["e"] / info["sigma"]

    out = pd.DataFrame({
        "d": info["d"],
        "ancla": info["ancla"],
        "e": info["e"],
        "sigma": info["sigma"],
        "z": z,
        "barras_restantes": info["barras_restantes"],
        "en_ventana_cierre": en_ventana_cierre,
        "ultima_barra_sesion": ultima_barra_sesion,
        "suficientes_barras": suficientes_barras,
    }, index=info.index)
    return out


def generate_signals(df_a, df_b, ancla_n, vol_n, ventana_cierre, k, salida_frac):
    info = _compute_e_sigma(df_a, df_b, ancla_n, vol_n)

    e = info["e"]
    sigma = info["sigma"]
    barras_restantes = info["barras_restantes"]

    valido = sigma.notna() & (sigma > 0) & e.notna()

    en_ventana_cierre = barras_restantes <= ventana_cierre
    suficientes_barras = barras_restantes >= 2
    ultima_barra_sesion = barras_restantes <= 1

    puede_entrar = valido & en_ventana_cierre & suficientes_barras

    barato = e < -k * sigma
    caro = e > k * sigma

    entradas_largo = (puede_entrar & barato).fillna(False)
    entradas_corto = (puede_entrar & caro).fillna(False)

    # exclusividad estricta: si ambas condiciones coincidieran (imposible
    # matematicamente con el mismo signo, pero por seguridad) se prioriza
    # ninguna.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    umbral_salida = salida_frac * k * sigma
    reversion = (e.abs() < umbral_salida).fillna(False)

    salidas_por_cierre = ultima_barra_sesion.fillna(False)

    salidas_largo = (reversion | salidas_por_cierre) & valido.fillna(False) | salidas_por_cierre
    salidas_corto = (reversion | salidas_por_cierre) & valido.fillna(False) | salidas_por_cierre

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto