import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 23, "int"),
    "lookback_bars": (2, 10, "int"),
    "vol_cap": (0.5, 3.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, lookback_bars, vol_cap, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    # suma de retornos de las lookback_bars barras anteriores ya cerradas
    suma_retornos_lookback = ret.rolling(window=lookback_bars).sum()

    rango = high - low
    rango_medio_lookback = rango.rolling(window=lookback_bars).mean()
    rango_medio_100 = rango.rolling(window=100).mean()

    ratio_volatilidad = rango_medio_lookback / rango_medio_100

    hora = df.index.hour
    es_hora_senal = pd.Series(hora == ((hora_entrada - 1) % 24), index=df.index)

    out = pd.DataFrame(
        {
            "retorno_barra": ret,
            "suma_retornos_lookback": suma_retornos_lookback,
            "rango_medio_lookback": rango_medio_lookback,
            "rango_medio_100": rango_medio_100,
            "ratio_volatilidad": ratio_volatilidad,
            "es_hora_senal": es_hora_senal.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, lookback_bars, vol_cap, hold_bars):
    ind = indicators(df, hora_entrada, lookback_bars, vol_cap, hold_bars)

    hora = df.index.hour
    hora_senal = (hora_entrada - 1) % 24

    es_barra_senal = hora == hora_senal

    franja_vendedora = ind["suma_retornos_lookback"] < 0
    sin_panico = ind["ratio_volatilidad"] <= vol_cap

    condicion_senal = es_barra_senal & franja_vendedora & sin_panico & ind["suma_retornos_lookback"].notna() & ind["ratio_volatilidad"].notna()

    # La señal se calcula en la barra hora_entrada-1 (cierre), y la entrada
    # ocurre en la barra siguiente (apertura de hora_entrada), que es la
    # siguiente fila del índice intradía horario.
    entradas = condicion_senal.shift(1).fillna(False)
    entradas = entradas.astype(bool)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entradas.to_numpy())
    for i in idx_entradas:
        j = i + hold_bars - 1
        if j < n:
            salidas.iloc[j] = True
        else:
            salidas.iloc[n - 1] = True

    return entradas, salidas