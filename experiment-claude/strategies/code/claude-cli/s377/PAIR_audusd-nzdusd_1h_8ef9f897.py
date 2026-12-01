import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.2, 1.2, "float"),
    "move_bars": (3, 30, "int"),
    "div_ratio": (1.2, 4.0, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana).mean().shift(1)
    desv = spread.rolling(ventana).std().shift(1)
    z = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, move_bars, div_ratio):
    spread, media, desv, z = _spread_stats(df_a, df_b, ventana)

    ret_a = df_a["close"].pct_change(move_bars)
    ret_b = df_b["close"].pct_change(move_bars)

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    # dislocación causada por una sola pata: la pata B se movió mucho más que A
    disloc_b_mueve = abs_ret_b > (div_ratio * abs_ret_a)
    # dislocación causada por la pata A
    disloc_a_mueve = abs_ret_a > (div_ratio * abs_ret_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["disloc_b_mueve"] = disloc_b_mueve
    out["disloc_a_mueve"] = disloc_a_mueve
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, move_bars, div_ratio):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, move_bars, div_ratio)
    z = ind["z"]
    disloc_b_mueve = ind["disloc_b_mueve"]
    disloc_a_mueve = ind["disloc_a_mueve"]

    valid = z.notna()

    # spread barato (z muy negativo) causado porque B (nzdusd) se movió solo:
    # B subió relativo a A -> largo el spread (comprar A, vender B)
    entradas_largo = valid & (z < -umbral_z) & disloc_b_mueve

    # spread caro (z muy positivo) causado porque A (audusd) se movió solo:
    # A subió relativo a B -> corto el spread (vender A, comprar B)
    entradas_corto = valid & (z > umbral_z) & disloc_a_mueve

    # exclusividad: si por algún borde coinciden ambas condiciones, se descartan las dos
    ambos = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambos
    entradas_corto = entradas_corto & ~ambos

    salidas_largo = valid & (z.abs() < umbral_salida_z)
    salidas_corto = valid & (z.abs() < umbral_salida_z)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto