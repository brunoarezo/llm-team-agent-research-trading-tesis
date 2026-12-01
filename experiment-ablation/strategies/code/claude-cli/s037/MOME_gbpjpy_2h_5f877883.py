import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 30, "int"),
    "impulso_mult": (1.0, 2.5, "float"),
    "vol_mult": (1.1, 2.0, "float"),
    "breakout_periodo": (5, 20, "int"),
    "barras_salida": (4, 16, "int"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, atr_periodo, impulso_mult, vol_mult, breakout_periodo, barras_salida):
    atr = _atr(df, atr_periodo)
    ret_barra = df["close"] - df["open"]
    umbral_impulso = impulso_mult * atr
    vol_media = df["volume"].rolling(atr_periodo, min_periods=atr_periodo).mean()
    umbral_volumen = vol_mult * vol_media
    max_previo = df["high"].rolling(breakout_periodo, min_periods=breakout_periodo).max().shift(1)
    sma_salida = df["close"].rolling(5, min_periods=5).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_barra"] = ret_barra
    out["umbral_impulso"] = umbral_impulso
    out["volumen"] = df["volume"]
    out["umbral_volumen"] = umbral_volumen
    out["max_previo"] = max_previo
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, atr_periodo, impulso_mult, vol_mult, breakout_periodo, barras_salida):
    ind = indicators(df, atr_periodo, impulso_mult, vol_mult, breakout_periodo, barras_salida)

    condicion_impulso = ind["ret_barra"] > ind["umbral_impulso"]
    condicion_volumen = ind["volumen"] > ind["umbral_volumen"]
    condicion_breakout = df["close"] > ind["max_previo"]

    entries = condicion_impulso & condicion_volumen & condicion_breakout
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    salida_por_media = (df["close"] < ind["sma_salida"]).fillna(False)
    entrada_precio = df["close"].where(entries).ffill()
    stop_nivel = (entrada_precio - impulso_mult * ind["atr"].where(entries).ffill())

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada_actual = np.nan
    stop_actual = np.nan

    close_vals = df["close"].values
    entries_vals = entries.values
    salida_media_vals = salida_por_media.values
    atr_vals = ind["atr"].values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close_vals[i]
            salir = False
            if precio_actual <= stop_actual:
                salir = True
            elif salida_media_vals[i]:
                salir = True
            elif barras_en_posicion >= barras_salida:
                salir = True
            if salir:
                exits_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada_actual = np.nan
                stop_actual = np.nan

        if (not en_posicion) and entries_vals[i]:
            en_posicion = True
            barras_en_posicion = 0
            precio_entrada_actual = close_vals[i]
            stop_actual = precio_entrada_actual - impulso_mult * atr_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits