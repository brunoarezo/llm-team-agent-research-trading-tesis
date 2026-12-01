import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 23, "int"),
    "ancho_h": (1, 8, "int"),
    "n_filtro": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_ini, ancho_h, n_filtro, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = high - low

    # SMA y rango medio calculados solo con barras ya cerradas: se usa el
    # valor de la barra previa (shift(1)) de una media que en sí misma solo
    # mira hacia atrás (rolling), evitando cualquier fuga de información.
    sma_close = close.rolling(window=n_filtro, min_periods=n_filtro).mean()
    sma_prev = sma_close.shift(1)

    avg_rango = rango.rolling(window=n_filtro, min_periods=n_filtro).mean()
    avg_rango_prev = avg_rango.shift(1)

    prev_close = close.shift(1)
    prev_rango = rango.shift(1)

    hora = pd.Series(df.index.hour, index=df.index)
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)  # viernes = 4

    # Distancia cíclica (0..23) desde el inicio de la ventana asiática.
    horas_desde_inicio = (hora - hora_ini) % 24
    en_ventana_horaria = (horas_desde_inicio < ancho_h).astype(int)

    out = pd.DataFrame(index=df.index)
    out["hora"] = hora
    out["dia_semana"] = dia_semana
    out["en_ventana_horaria"] = en_ventana_horaria
    out["sma_prev"] = sma_prev
    out["prev_close"] = prev_close
    out["avg_rango_prev"] = avg_rango_prev
    out["prev_rango"] = prev_rango

    return out


def generate_signals(df, hora_ini, ancho_h, n_filtro, hold_bars):
    ind = indicators(df, hora_ini, ancho_h, n_filtro, hold_bars)

    es_viernes = ind["dia_semana"] == 4
    en_ventana = ind["en_ventana_horaria"] == 1
    tendencia_alcista = ind["prev_close"] > ind["sma_prev"]
    baja_actividad = ind["prev_rango"] < ind["avg_rango_prev"]

    entries = (es_viernes & en_ventana & tendencia_alcista & baja_actividad)
    entries = entries.fillna(False)

    # Salida fija hold_bars barras después de cada entrada: el valor de
    # exits en la barra t es el valor de entries en la barra t-hold_bars,
    # sin usar información futura.
    exits = entries.shift(hold_bars, fill_value=False)
    exits = exits.astype(bool)
    entries = entries.astype(bool)

    return entries, exits