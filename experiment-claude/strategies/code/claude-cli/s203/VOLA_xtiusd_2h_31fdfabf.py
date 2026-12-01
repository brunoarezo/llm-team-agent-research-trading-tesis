import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "contrac": (0.5, 1.0, "float"),
    "tend_n": (10, 60, "int"),
    "obj_pct": (0.01, 0.08, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, rango_n, contrac, tend_n, obj_pct, hold_max):
    rango = df["high"] - df["low"]
    rango_media = rango.rolling(rango_n).mean()
    volume_prev = df["volume"].shift(1)
    rango_prev = rango.shift(1)
    ma_tend = df["close"].rolling(tend_n).mean()

    contraccion_actual = rango < (rango_prev * contrac)
    contraccion_previa = rango_prev < (rango_media.shift(1) * contrac)
    volumen_decreciente = df["volume"] < volume_prev
    tendencia_alcista = df["close"] > ma_tend

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_media"] = rango_media
    out["ma_tend"] = ma_tend
    out["contraccion_actual"] = contraccion_actual.astype(float)
    out["contraccion_previa"] = contraccion_previa.astype(float)
    out["volumen_decreciente"] = volumen_decreciente.astype(float)
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    return out


def generate_signals(df, rango_n, contrac, tend_n, obj_pct, hold_max):
    ind = indicators(df, rango_n, contrac, tend_n, obj_pct, hold_max)

    setup = (
        (ind["contraccion_actual"] > 0)
        & (ind["contraccion_previa"] > 0)
        & (ind["volumen_decreciente"] > 0)
        & (ind["tendencia_alcista"] > 0)
    )

    entries = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    ma_tend = ind["ma_tend"].values
    entradas_idx = np.where(entries.values)[0]

    in_pos = False
    entry_price = np.nan
    entry_i = -1

    for i in range(n):
        if not in_pos and entries.iloc[i]:
            in_pos = True
            entry_price = close[i]
            entry_i = i
            continue

        if in_pos:
            hit_target = close[i] >= entry_price * (1.0 + obj_pct)
            hit_trend_break = (not np.isnan(ma_tend[i])) and close[i] < ma_tend[i]
            hit_time = (i - entry_i) >= hold_max

            if hit_target or hit_trend_break or hit_time:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_i = -1

    return entries, exits