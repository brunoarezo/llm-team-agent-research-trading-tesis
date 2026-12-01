import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mecha_r": (0.5, 4.0, "float"),
    "mecha_pct": (0.3, 0.7, "float"),
    "look_n": (5, 30, "int"),
    "hold_bars": (5, 40, "int"),
    "close_pos": (0.5, 0.9, "float"),
}


def indicators(df, mecha_r, mecha_pct, look_n, hold_bars, close_pos):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    cuerpo = (close - open_).abs()
    rango = high - low
    mecha_inferior = (np.minimum(open_, close) - low).clip(lower=0)

    cuerpo_safe = cuerpo.replace(0, np.nan)
    wick_ratio = mecha_inferior / cuerpo_safe
    # Cuerpo nulo (doji): ratio se define como infinito si hay mecha, cero si no.
    wick_ratio = wick_ratio.where(cuerpo > 0, np.where(mecha_inferior > 0, np.inf, 0.0))

    rango_safe = rango.replace(0, np.nan)
    wick_pct_rango = (mecha_inferior / rango_safe).fillna(0.0)
    close_en_rango = ((close - low) / rango_safe).fillna(0.0)

    look_n_i = int(look_n)
    low_min_look = low.rolling(look_n_i, min_periods=look_n_i).min()
    es_minimo_look = (low <= low_min_look).astype(float)

    out = pd.DataFrame(index=df.index)
    out["cuerpo"] = cuerpo
    out["rango"] = rango
    out["mecha_inferior"] = mecha_inferior
    out["wick_ratio"] = wick_ratio
    out["wick_pct_rango"] = wick_pct_rango
    out["close_en_rango"] = close_en_rango
    out["low_min_look"] = low_min_look
    out["es_minimo_look"] = es_minimo_look
    return out


def generate_signals(df, mecha_r, mecha_pct, look_n, hold_bars, close_pos):
    ind = indicators(df, mecha_r, mecha_pct, look_n, hold_bars, close_pos)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    senal = (
        (ind["wick_ratio"] > mecha_r)
        & (ind["wick_pct_rango"] > mecha_pct)
        & (ind["close_en_rango"] > close_pos)
        & (ind["es_minimo_look"] > 0.5)
    )
    senal = senal.fillna(False)

    entradas = senal.copy()

    # Se ejecuta en la apertura de la barra siguiente: el motor de backtest
    # desplaza la ejecución un paso, aquí solo marcamos la barra de la señal.
    pos_idx = pd.Series(np.arange(len(df)), index=df.index, dtype="float64")

    pos_ultima_senal = pos_idx.where(senal).ffill()
    high_ultima_senal = high.where(senal).ffill()
    low_ultima_senal = low.where(senal).ffill()

    pos_entrada = pos_ultima_senal + 1
    barras_desde_entrada = pos_idx - pos_entrada

    posicion_activa = pos_entrada.notna() & (pos_idx >= pos_entrada)

    salida_por_maximo = posicion_activa & (close > high_ultima_senal)
    salida_por_minimo = posicion_activa & (close < low_ultima_senal)
    salida_por_tiempo = posicion_activa & (barras_desde_entrada >= int(hold_bars))

    salidas = (salida_por_maximo | salida_por_minimo | salida_por_tiempo).fillna(False)

    return entradas, salidas