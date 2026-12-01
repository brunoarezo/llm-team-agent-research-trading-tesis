import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "lookback_ret": (2, 20, "int"),
    "corr_max": (0.2, 0.9, "float"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desvio = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desvio
    return spread, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, lookback_ret, corr_max):
    spread, media, desvio, z = _spread_stats(df_a, df_b, ventana)

    ret_a = df_a["close"].pct_change(lookback_ret)
    ret_b = df_b["close"].pct_change(lookback_ret)
    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    mayor_es_a = abs_ret_a >= abs_ret_b
    ret_menor_abs = abs_ret_a.where(~mayor_es_a, abs_ret_b)
    ret_mayor_abs = abs_ret_a.where(mayor_es_a, abs_ret_b)

    ratio_asimetria = ret_menor_abs / ret_mayor_abs.replace(0.0, np.nan)
    dislocacion_asimetrica = ratio_asimetria < corr_max

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ret_menor_abs"] = ret_menor_abs
    out["ret_mayor_abs"] = ret_mayor_abs
    out["ratio_asimetria"] = ratio_asimetria
    out["dislocacion_asimetrica"] = dislocacion_asimetrica
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, lookback_ret, corr_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, lookback_ret, corr_max)

    z = ind["z"]
    dislocado = ind["dislocacion_asimetrica"].fillna(False)

    spread_barato = (z < -umbral_entrada) & dislocado
    spread_caro = (z > umbral_entrada) & dislocado

    entradas_largo = spread_barato & (~spread_caro)
    entradas_corto = spread_caro & (~spread_barato)

    salidas = z.abs() < umbral_salida
    salidas_largo = salidas.copy()
    salidas_corto = salidas.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto