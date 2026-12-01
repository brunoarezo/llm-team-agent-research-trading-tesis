import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes, día de reposición de cobertura
    "hora_entrada": (0, 23, "int"),    # hora (índice del dataframe) de apertura de la ventana
    "n_filtro": (5, 30, "int"),        # longitud de la media móvil de filtro y del lookback de stop
    "hold_barras": (6, 42, "int"),     # nº de barras que se mantiene el tramo direccional
}


def indicators(df, dia_entrada, hora_entrada, n_filtro, hold_barras):
    idx = df.index
    close = df["close"]
    low = df["low"]

    dia_semana = pd.Series(idx.dayofweek, index=idx).astype(float)
    hora = pd.Series(idx.hour, index=idx).astype(float)

    # Media móvil de dirección estructural, solo con barras ya cerradas (incluye la actual).
    ma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    # Mínimo de las n_filtro barras PREVIAS a la barra actual (shift(1) excluye la barra en curso).
    min_filtro_prev = low.rolling(window=n_filtro, min_periods=n_filtro).min().shift(1)

    ventana_calendario = ((dia_semana == dia_entrada) & (hora == hora_entrada)).astype(float)

    out = pd.DataFrame(
        {
            "dia_semana": dia_semana,
            "hora": hora,
            "ma_filtro": ma_filtro,
            "min_filtro_prev": min_filtro_prev,
            "ventana_calendario": ventana_calendario,
        },
        index=idx,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_filtro, hold_barras):
    ind = indicators(df, dia_entrada, hora_entrada, n_filtro, hold_barras)
    close = df["close"]
    low = df["low"]

    ventana = ind["ventana_calendario"].astype(bool)
    filtro_direccion = close > ind["ma_filtro"]

    # Entrada: barra de apertura de la ventana semanal + cierre por encima del filtro estructural.
    entries = (ventana & filtro_direccion).fillna(False)

    # Salida por tiempo: hold_barras barras después de cada entrada.
    time_exit = entries.shift(hold_barras, fill_value=False)

    # Nivel de stop fijado en la barra de entrada (mínimo de las n_filtro barras previas),
    # propagado hacia adelante solo durante la ventana de mantenimiento (hold_barras barras).
    stop_level = ind["min_filtro_prev"].where(entries).ffill(limit=hold_barras)
    stop_exit = (low < stop_level).fillna(False)

    exits = (time_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits