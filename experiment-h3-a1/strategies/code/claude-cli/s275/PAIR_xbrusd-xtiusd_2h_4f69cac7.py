import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),     # ventana para la media y la vol del spread (barras de 2h)
    "z_in": (1.0, 3.0, "float"),     # umbral de entrada por dislocacion del diferencial
    "z_out": (0.2, 0.9, "float"),    # umbral de salida por retorno al ancla (siempre < z_in)
    "z_stop": (3.2, 6.0, "float"),   # umbral de salida por ruptura estructural (siempre > z_in)
    "v_min": (0.5, 1.5, "float"),    # filtro: solo operar si la vol reciente del spread es suficiente
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, v_min):
    ventana = int(ventana)

    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    # Spread en dolares por barril: xbrusd (A) - xtiusd (B). Ancla = diferencia, no cociente,
    # porque el arbitraje fisico (coste de transporte maritimo) acota una distancia en USD.
    spread = close_a - close_b

    base = spread.rolling(ventana, min_periods=ventana).mean()
    resid = spread - base

    vol = resid.rolling(ventana, min_periods=ventana).std(ddof=0)
    vol_safe = vol.replace(0.0, np.nan)
    z = resid / vol_safe

    # Vol de referencia de largo plazo (4x la ventana) para exigir amplitud minima:
    # no operar dislocaciones cuya vol actual sea inferior al coste real de cruzar las dos patas.
    vol_ma = vol.rolling(ventana * 4, min_periods=ventana * 4).mean()
    vol_ratio = vol / vol_ma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread.reindex(df_a.index)
    out["base"] = base.reindex(df_a.index)
    out["vol"] = vol.reindex(df_a.index)
    out["z"] = z.reindex(df_a.index)
    out["vol_ma"] = vol_ma.reindex(df_a.index)
    out["vol_ratio"] = vol_ratio.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, v_min):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, v_min)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    vol_filter = (vol_ratio >= v_min).fillna(False)

    # Spread barato (z muy negativo) -> largo xbrusd / corto xtiusd.
    # Se excluye la zona mas alla de z_stop para no abrir posiciones nuevas dentro
    # de una ruptura estructural ya en marcha (z_stop > z_in por construccion del rango).
    entradas_largo = ((z <= -z_in) & (z > -z_stop) & vol_filter).fillna(False)

    # Spread caro (z muy positivo) -> corto xbrusd / largo xtiusd.
    entradas_corto = ((z >= z_in) & (z < z_stop) & vol_filter).fillna(False)

    # Salida por retorno al ancla (|z| <= z_out) o por ruptura estructural (|z| >= z_stop).
    salidas_largo = ((z >= -z_out) | (z <= -z_stop)).fillna(False)
    salidas_corto = ((z <= z_out) | (z >= z_stop)).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto