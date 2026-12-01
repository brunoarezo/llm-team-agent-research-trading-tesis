import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (20, 23, "int"),
    "pos_cierre": (0.5, 0.9, "float"),
    "sma_n": (10, 60, "int"),
    "hold_bars": (5, 12, "int"),
}


def indicators(df, hora_entrada, pos_cierre, sma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    pos_en_rango = (close - low) / rango
    pos_en_rango = pos_en_rango.where(rango > 0, np.nan)

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    hora_utc = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["sma"] = sma
    out["hora_utc"] = hora_utc
    out["rango"] = rango
    return out


def generate_signals(df, hora_entrada, pos_cierre, sma_n, hold_bars):
    ind = indicators(df, hora_entrada, pos_cierre, sma_n, hold_bars)

    close = df["close"]
    hora_utc = ind["hora_utc"]

    # Condiciones evaluadas con la última barra YA CERRADA (shift(1))
    pos_prev = ind["pos_en_rango"].shift(1)
    sma_prev = ind["sma"].shift(1)
    close_prev = close.shift(1)
    rango_prev = ind["rango"].shift(1)

    es_hora_entrada = hora_utc == hora_entrada
    cierre_firme = pos_prev >= pos_cierre
    regimen_alcista = close_prev > sma_prev
    rango_valido = rango_prev > 0

    entries = es_hora_entrada & cierre_firme & regimen_alcista & rango_valido
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars

    exits = pd.Series(False, index=df.index)
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits