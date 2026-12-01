import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "hora_salida": (5, 10, "int"),
    "atr_n": (6, 24, "int"),
    "atr_mult": (1.0, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, hora_salida, atr_n, atr_mult):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(window=500, min_periods=atr_n).median()

    is_sunday = df.index.dayofweek == 6
    is_monday = df.index.dayofweek == 0
    hour = df.index.hour

    entry_hour_match = is_sunday & (hour == hora_entrada)
    exit_hour_match = is_monday & (hour == hora_salida)

    calm_weekend = atr <= (atr_mult * atr_median)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median_500"] = atr_median
    out["atr_ratio"] = atr / atr_median
    out["entry_hour_match"] = entry_hour_match.astype(float)
    out["exit_hour_match"] = exit_hour_match.astype(float)
    out["calm_weekend"] = calm_weekend.astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, atr_n, atr_mult):
    ind = indicators(df, hora_entrada, hora_salida, atr_n, atr_mult)

    entries = (ind["entry_hour_match"] > 0) & (ind["calm_weekend"] > 0)
    entries = entries.fillna(False)

    exits = (ind["exit_hour_match"] > 0).fillna(False)

    return entries, exits