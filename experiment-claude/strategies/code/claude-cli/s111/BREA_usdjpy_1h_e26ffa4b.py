import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_fin": (2, 10, "int"),
    "london_ini": (5, 14, "int"),
    "compresion_pct": (20.0, 90.0, "float"),
    "lookback_dias": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
}

_LONDON_WINDOW_HORAS = 6  # ancho fijo de la ventana de entrada tras la apertura de Londres


def _rango_asiatico(df, asia_fin):
    hora = df.index.hour
    fecha = pd.Series(df.index.date, index=df.index)

    en_asia = hora < asia_fin

    high_asia = df["high"].where(en_asia)
    low_asia = df["low"].where(en_asia)

    # Máximo/mínimo acumulado dentro de la ventana asiática, sin usar nada
    # posterior a la barra actual.
    asian_high = high_asia.groupby(fecha).cummax()
    asian_low = low_asia.groupby(fecha).cummin()

    # Tras cerrar la ventana asiática el valor queda fijo el resto del día
    # (ffill solo propaga hacia adelante, nunca hacia atrás).
    asian_high = asian_high.groupby(fecha).ffill()
    asian_low = asian_low.groupby(fecha).ffill()

    return fecha, hora, asian_high, asian_low


def indicators(df, asia_fin, london_ini, compresion_pct, lookback_dias, hold_bars):
    fecha, hora, asian_high, asian_low = _rango_asiatico(df, asia_fin)

    asian_range = asian_high - asian_low

    # Amplitud final del día (constante una vez cerrada la ventana asiática,
    # ya disponible durante la ventana de Londres del mismo día).
    rango_diario = asian_range.groupby(fecha).last()

    # Umbral de compresión: percentil de las amplitudes de los 'lookback_dias'
    # días PREVIOS. shift(1) es a nivel diario y mira hacia atrás, nunca al
    # día en curso ni a días futuros.
    umbral_diario = (
        rango_diario.shift(1)
        .rolling(window=lookback_dias, min_periods=lookback_dias)
        .quantile(compresion_pct / 100.0)
    )
    umbral = fecha.map(umbral_diario)

    comprimido = (asian_range <= umbral).astype(float)

    dist_a_ruptura = df["close"] - asian_high

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_range"] = asian_range
    out["umbral_compresion"] = umbral
    out["comprimido"] = comprimido
    out["dist_a_ruptura"] = dist_a_ruptura
    out["hora"] = hora.astype(float)
    return out


def generate_signals(df, asia_fin, london_ini, compresion_pct, lookback_dias, hold_bars):
    ind = indicators(df, asia_fin, london_ini, compresion_pct, lookback_dias, hold_bars)
    fecha = pd.Series(df.index.date, index=df.index)
    hora = ind["hora"].astype(int)

    ventana_londres = (hora >= london_ini) & (hora < london_ini + _LONDON_WINDOW_HORAS)

    ruptura = ventana_londres & (df["close"] > ind["asian_high"]) & (ind["comprimido"] > 0.5)

    # Solo la primera ruptura del día cuenta como señal (cumsum usa únicamente
    # la barra actual y las anteriores del mismo día).
    conteo_dia = ruptura.groupby(fecha).cumsum()
    entradas_bruto = ruptura & (conteo_dia == 1)

    n = len(df)
    close = df["close"].to_numpy()
    asian_high_arr = ind["asian_high"].to_numpy()
    hora_arr = hora.to_numpy()
    entradas_arr = entradas_bruto.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    idx_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_en_pos = i - idx_entrada
            ruptura_fallida = close[i] < asian_high_arr[i]
            fin_del_dia = hora_arr[i] == 23
            if barras_en_pos >= hold_bars or ruptura_fallida or fin_del_dia:
                exits[i] = True
                en_posicion = False

        if (not en_posicion) and entradas_arr[i] and hora_arr[i] < 23:
            entries[i] = True
            en_posicion = True
            idx_entrada = i

    if en_posicion:
        exits[-1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits