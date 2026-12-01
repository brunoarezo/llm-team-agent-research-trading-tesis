import pandas as pd
import numpy as np

PARAM_SPACE = {
    "filtro_n": (2, 20, "int"),          # nº de barras de 4h para medir el retorno acumulado previo (debilidad)
    "bloque_entrada": (0, 5, "int"),     # bloque horario UTC del jueves para entrar: hora = bloque_entrada * 4
    "bloque_salida": (0, 5, "int"),      # bloque horario UTC del viernes para salir: hora = bloque_salida * 4
    "atr_period": (5, 30, "int"),        # nº de barras para el ATR usado en el stop
    "stop_atr": (0.5, 5.0, "float"),     # múltiplo de ATR para el stop de protección
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, filtro_n, bloque_entrada, bloque_salida, atr_period, stop_atr):
    hora_entrada = int(bloque_entrada) * 4
    hora_salida = int(bloque_salida) * 4

    dow = df.index.dayofweek
    hour = df.index.hour

    # Retorno acumulado de las últimas `filtro_n` barras (solo pasado, causal).
    ret_filtro = df["close"] / df["close"].shift(filtro_n) - 1.0

    # ATR de `atr_period` barras (solo pasado).
    tr = _true_range(df)
    atr = tr.rolling(atr_period).mean()

    is_thursday_entry_bar = pd.Series((dow == 3) & (hour == hora_entrada), index=df.index)
    is_friday_exit_bar = pd.Series((dow == 4) & (hour == hora_salida), index=df.index)

    # Condición de entrada: debilidad reciente (retorno acumulado <= 0) en el bloque horario del jueves elegido.
    entry_candidate = is_thursday_entry_bar & (ret_filtro <= 0)

    # Precio y ATR "de entrada" propagados hacia adelante solo desde la última entrada observada (causal).
    entry_price = df["close"].where(entry_candidate).ffill()
    entry_atr = atr.where(entry_candidate).ffill()
    stop_level = entry_price - stop_atr * entry_atr

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["ret_filtro"] = ret_filtro
    out["atr"] = atr
    out["is_thursday_entry_bar"] = is_thursday_entry_bar
    out["is_friday_exit_bar"] = is_friday_exit_bar
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    out["dist_to_stop"] = df["close"] - stop_level
    return out


def generate_signals(df, filtro_n, bloque_entrada, bloque_salida, atr_period, stop_atr):
    ind = indicators(df, filtro_n, bloque_entrada, bloque_salida, atr_period, stop_atr)

    # Entrada: única condición, sin contradicciones -> jueves, bloque horario elegido, retorno reciente <= 0.
    entries = ind["is_thursday_entry_bar"] & (ind["ret_filtro"] <= 0) & ind["ret_filtro"].notna()
    entries = entries.fillna(False)

    # Salida por tiempo: bloque horario elegido del viernes.
    time_exit = ind["is_friday_exit_bar"].fillna(False)

    # Salida por stop: precio actual cae por debajo del nivel de stop calculado desde la última entrada.
    stop_exit = (df["close"] < ind["stop_level"]) & ind["stop_level"].notna()
    stop_exit = stop_exit.fillna(False)

    exits = (time_exit | stop_exit).astype(bool)
    entries = entries.astype(bool)

    return entries, exits