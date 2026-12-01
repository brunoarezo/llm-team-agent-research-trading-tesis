import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 11, "int"),
    "hora_salida": (13, 16, "int"),
    "sma_n": (10, 60, "int"),
}


def indicators(df, hora_entrada, hora_salida, sma_n):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close_vs_sma"] = close - sma
    out["dayofweek"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, hora_salida, sma_n):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    # Condición de filtro: el cierre del martes debe estar por debajo de su SMA.
    # Se usa el último valor conocido del martes en cada barra (forward-fill dentro
    # del propio martes, sin mirar al futuro) y se propaga hasta el miércoles.
    is_tuesday = pd.Series(dow == 1, index=idx)
    tuesday_below_sma = (close < sma) & is_tuesday

    # Para cada barra, marcar si el martes correspondiente (el más reciente pasado)
    # cerró por debajo de su SMA en su última barra observada. Usamos ffill sobre
    # una serie que solo tiene valores en barras del martes; como es información
    # ya conocida en el pasado (barras anteriores a la actual), no hay fuga de datos.
    tuesday_signal = tuesday_below_sma.where(is_tuesday)
    tuesday_signal_ffill = tuesday_signal.ffill()
    tuesday_condition = tuesday_signal_ffill.fillna(False).astype(bool)

    is_wednesday = (dow == 2)
    is_entry_hour = (hour == hora_entrada)
    entries_raw = is_wednesday & is_entry_hour

    entries = pd.Series(entries_raw, index=idx) & tuesday_condition

    is_thursday = (dow == 3)
    is_exit_hour = (hour == hora_salida)
    exits = pd.Series(is_thursday & is_exit_hour, index=idx)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits