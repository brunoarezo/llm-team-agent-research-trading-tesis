import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (2, 20, "int"),
    "sma_trend": (10, 100, "int"),
    "dias_mask": (0, 6, "int"),
}


def _dias_desde_mask(dias_mask):
    # dias_mask entero 0-6 se mapea a uno de 7 conjuntos de días predefinidos,
    # de menor a mayor cobertura, siempre centrados en lun/mie/vie.
    combos = [
        {0, 2, 4},          # lunes, miercoles, viernes (default)
        {0, 2},             # lunes, miercoles
        {2, 4},             # miercoles, viernes
        {0, 4},             # lunes, viernes
        {0, 1, 2, 3, 4},    # toda la semana laboral
        {0, 2, 3, 4},       # lunes, miercoles, jueves, viernes
        {0, 1, 2, 4},       # lunes, martes, miercoles, viernes
    ]
    idx = int(dias_mask) % len(combos)
    return combos[idx]


def indicators(df, hora_entrada, hold_bars, sma_trend, dias_mask):
    close = df["close"]

    sma = close.rolling(window=sma_trend, min_periods=sma_trend).mean()

    hora = df.index.hour.to_series(index=df.index)
    dia_semana = df.index.dayofweek.to_series(index=df.index)

    dias_validos = _dias_desde_mask(dias_mask)
    dia_en_set = dia_semana.isin(dias_validos).astype(float)
    hora_coincide = (hora == int(hora_entrada)).astype(float)

    close_sobre_sma = (close.shift(1) > sma.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma
    out["hora"] = hora
    out["dia_semana"] = dia_semana
    out["dia_en_set"] = dia_en_set
    out["hora_coincide"] = hora_coincide
    out["close_sobre_sma"] = close_sobre_sma

    return out


def generate_signals(df, hora_entrada, hold_bars, sma_trend, dias_mask):
    close = df["close"]

    sma = close.rolling(window=sma_trend, min_periods=sma_trend).mean()

    hora = df.index.hour.to_series(index=df.index)
    dia_semana = df.index.dayofweek.to_series(index=df.index)

    dias_validos = _dias_desde_mask(dias_mask)
    dia_en_set = dia_semana.isin(dias_validos)
    hora_coincide = hora == int(hora_entrada)

    close_sobre_sma = close.shift(1) > sma.shift(1)

    entries = (hora_coincide & dia_en_set & close_sobre_sma).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    n = len(df)
    exit_positions = entry_idx + int(hold_bars)
    valid = exit_positions[exit_positions < n]
    exits.iloc[valid] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits