import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (40, 150, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "conc_min": (1.2, 4.0, "float"),
    "act_min": (0.9, 2.0, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, conc_min, act_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_a_media = vol_a.rolling(ventana, min_periods=ventana).mean()
    vol_b_media = vol_b.rolling(ventana, min_periods=ventana).mean()

    conc_a_sobre_b = ret_a.abs() > conc_min * ret_b.abs()
    conc_b_sobre_a = ret_b.abs() > conc_min * ret_a.abs()

    act_a = vol_a > act_min * vol_a_media
    act_b = vol_b > act_min * vol_b_media

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["desv"] = desv
    df["z"] = z
    df["ret_a"] = ret_a
    df["ret_b"] = ret_b
    df["vol_a_media"] = vol_a_media
    df["vol_b_media"] = vol_b_media
    df["conc_b_sobre_a"] = conc_b_sobre_a
    df["conc_a_sobre_b"] = conc_a_sobre_b
    df["act_a"] = act_a
    df["act_b"] = act_b

    return df


def generate_signals(df_a, df_b, ventana, z_in, z_out, conc_min, act_min):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, conc_min, act_min)

    z = ind["z"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]

    valido = z.notna() & ret_a.notna() & ret_b.notna()

    # Spread barato -> largo del spread (comprar A/audusd, vender B/nzdusd)
    # dislocacion causada por una subida propia de la pata B (nzdusd)
    cond_barato = (
        (z < -z_in)
        & (ret_b > 0)
        & ind["conc_b_sobre_a"]
        & ind["act_b"]
        & valido
    )

    # Spread caro -> corto del spread (vender A/audusd, comprar B/nzdusd)
    # dislocacion causada por una subida propia de la pata A (audusd)
    cond_caro = (
        (z > z_in)
        & (ret_a > 0)
        & ind["conc_a_sobre_b"]
        & ind["act_a"]
        & valido
    )

    entradas_largo = cond_barato & (~cond_caro)
    entradas_corto = cond_caro & (~cond_barato)

    condicion_salida = (z.abs() < z_out) & valido

    salidas_largo = condicion_salida.copy()
    salidas_corto = condicion_salida.copy()

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto