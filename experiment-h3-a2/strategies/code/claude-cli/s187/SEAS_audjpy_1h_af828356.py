import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (17, 22, "int"),
    "sma_regimen": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, sma_regimen, hold_bars):
    close = df["close"]

    sma = close.rolling(window=sma_regimen, min_periods=sma_regimen).mean()
    hora_utc = pd.Series(df.index.hour, index=df.index)

    close_prev = close.shift(1)
    sma_prev = sma.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_regimen"] = sma
    out["close_prev"] = close_prev
    out["sma_prev"] = sma_prev
    out["margen_regimen_carry"] = close_prev - sma_prev
    out["hora_utc"] = hora_utc
    out["es_franja_pre_corte"] = (hora_utc == hora_entrada).astype(float)

    return out


def generate_signals(df, hora_entrada, sma_regimen, hold_bars):
    close = df["close"]

    sma = close.rolling(window=sma_regimen, min_periods=sma_regimen).mean()
    close_prev = close.shift(1)
    sma_prev = sma.shift(1)

    hora_utc = pd.Series(df.index.hour, index=df.index)

    en_franja_pre_corte = hora_utc == hora_entrada
    regimen_carry_activo = close_prev > sma_prev

    entries = (en_franja_pre_corte & regimen_carry_activo).fillna(False)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits