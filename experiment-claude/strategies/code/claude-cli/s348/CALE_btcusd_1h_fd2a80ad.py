import pandas as pd
import numpy as np

# Día de la semana fijos según la idea (lunes=0 ... domingo=6):
#   domingo = 6 (entrada), martes = 1 (salida)
DIA_ENTRADA = 6
DIA_SALIDA = 1

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ma_filtro": (10, 100, "int"),
    "stop_pct": (2.0, 15.0, "float"),
}


def indicators(df, hora_entrada, ma_filtro, stop_pct):
    close = df["close"]

    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    es_barra_entrada = (dow == DIA_ENTRADA) & (hour == hora_entrada)
    es_barra_salida = (dow == DIA_SALIDA) & (hour == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ma_filtro"] = ma
    out["debajo_ma"] = (close < ma).astype(float)
    out["es_barra_entrada"] = es_barra_entrada.astype(float)
    out["es_barra_salida"] = es_barra_salida.astype(float)
    return out


def generate_signals(df, hora_entrada, ma_filtro, stop_pct):
    close = df["close"]
    n = len(df)

    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    es_barra_entrada = (dow == DIA_ENTRADA) & (hour == hora_entrada)
    es_barra_salida = (dow == DIA_SALIDA) & (hour == hora_entrada)

    señal_entrada = es_barra_entrada & (close < ma)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    entrada_vals = señal_entrada.values
    salida_vals = es_barra_salida.values
    stop_mult = 1.0 - stop_pct / 100.0

    en_posicion = False
    precio_entrada = 0.0

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                entries[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
        else:
            # salida anticipada por stop de pérdida flotante
            if close_vals[i] <= precio_entrada * stop_mult:
                exits[i] = True
                en_posicion = False
            elif salida_vals[i]:
                exits[i] = True
                en_posicion = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits