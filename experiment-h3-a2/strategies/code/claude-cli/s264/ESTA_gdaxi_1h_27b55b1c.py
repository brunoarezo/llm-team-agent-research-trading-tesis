import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 10, "int"),
    "hora_salida": (15, 17, "int"),
    "periodo_atr": (10, 40, "int"),
    "vol_max": (1.2, 3.0, "float"),
    "periodo_mediana": (200, 800, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, hora_entrada, hora_salida, periodo_atr, vol_max, periodo_mediana):
    tr = _true_range(df)
    atr = tr.rolling(periodo_atr, min_periods=periodo_atr).mean()
    atr_mediana = atr.rolling(periodo_mediana, min_periods=periodo_mediana).median()
    ratio = atr / atr_mediana

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["ratio_vol"] = ratio
    out["hora"] = hora
    out["regimen_ok"] = ratio < vol_max
    return out


def generate_signals(df, hora_entrada, hora_salida, periodo_atr, vol_max, periodo_mediana):
    ind = indicators(df, hora_entrada, hora_salida, periodo_atr, vol_max, periodo_mediana)

    hora = ind["hora"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    entries = (hora == hora_entrada) & regimen_ok
    exits = (hora == hora_salida)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits