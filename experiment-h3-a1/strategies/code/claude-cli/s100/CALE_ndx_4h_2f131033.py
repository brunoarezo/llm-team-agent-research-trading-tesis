import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 22, "int"),
    "hora_salida": (0, 16, "int"),
    "tendencia_n": (10, 60, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, hora_entrada, hora_salida, tendencia_n, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    dia_semana = pd.Series(df.index.weekday, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)

    es_jueves = dia_semana == 3
    es_lunes = dia_semana == 0

    entrada_bruta = es_jueves & (hora == hora_entrada) & (close > sma_tendencia)

    entry_id = entrada_bruta.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount().astype(float)
    bars_since_entry = bars_since_entry.where(entry_id > 0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["dia_semana"] = dia_semana.astype(float)
    out["hora"] = hora.astype(float)
    out["bars_since_entry"] = bars_since_entry
    out["es_lunes_hora_salida"] = (es_lunes & (hora >= hora_salida)).astype(float)

    return out


def generate_signals(df, hora_entrada, hora_salida, tendencia_n, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    dia_semana = pd.Series(df.index.weekday, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)

    es_jueves = dia_semana == 3
    es_lunes = dia_semana == 0

    entries = es_jueves & (hora == hora_entrada) & (close > sma_tendencia)
    entries = entries.fillna(False)

    entry_id = entries.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount()

    tiene_posicion = entry_id > 0

    salida_por_lunes = es_lunes & (hora >= hora_salida) & tiene_posicion
    salida_por_tiempo_max = (bars_since_entry >= hold_max) & tiene_posicion

    exits = (salida_por_lunes | salida_por_tiempo_max).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits