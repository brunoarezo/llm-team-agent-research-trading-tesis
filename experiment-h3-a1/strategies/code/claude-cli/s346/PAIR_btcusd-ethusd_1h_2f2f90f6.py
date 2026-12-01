import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 500, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "vel_len": (2, 24, "int"),
    "vel_min": (0.3, 2.5, "float"),
}


def _spread_stats(df_a, df_b, ventana_larga):
    close_a = df_a["close"]
    close_b = df_b["close"]
    s = np.log(close_b) - np.log(close_a)
    media = s.rolling(ventana_larga, min_periods=ventana_larga).mean()
    resid = s - media
    sigma = resid.rolling(ventana_larga, min_periods=ventana_larga).std()
    z = resid / sigma
    return s, media, resid, sigma, z


def indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, vel_len, vel_min):
    s, media, resid, sigma, z = _spread_stats(df_a, df_b, ventana_larga)
    delta = z - z.shift(vel_len)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_larga"] = media
    out["resid"] = resid
    out["sigma"] = sigma
    out["z"] = z
    out["delta_z"] = delta
    return out


def generate_signals(df_a, df_b, ventana_larga, z_entrada, z_salida, vel_len, vel_min):
    s, media, resid, sigma, z = _spread_stats(df_a, df_b, ventana_larga)
    delta = z - z.shift(vel_len)

    valido = z.notna() & delta.notna()

    # Spread BARATO -> largo spread (comprar B/ethusd, vender A/btcusd)
    entradas_largo = valido & (z <= -z_entrada) & (delta <= -vel_min)
    # Spread CARO -> corto spread (vender B/ethusd, comprar A/btcusd)
    entradas_corto = valido & (z >= z_entrada) & (delta >= vel_min)

    # Por seguridad, exclusión mutua explícita (no deberían solaparse nunca)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = z.notna() & (z >= -z_salida)
    salidas_corto = z.notna() & (z <= z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto