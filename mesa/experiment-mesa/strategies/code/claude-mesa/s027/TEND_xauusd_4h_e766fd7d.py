import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (3, 30, "int"),
    "margen_atr": (0.2, 2.0, "float"),
    "hold": (2, 6, "int"),
}


def _daily_blocks(df):
    hour = df.index.hour
    day = df.index.normalize()

    r_intra = df["close"] / df["open"] - 1.0

    ny_mask = (hour == 16) | (hour == 20)
    asia_mask = (hour == 0) | (hour == 4)

    ny_contrib = r_intra.where(ny_mask, 0.0)
    asia_contrib = r_intra.where(asia_mask, 0.0)

    ny_day = ny_contrib.groupby(day).sum()
    asia_day = asia_contrib.groupby(day).sum()

    high_day = df["high"].groupby(day).max()
    low_day = df["low"].groupby(day).min()
    tr_day = high_day - low_day

    return day, ny_day, asia_day, tr_day


def indicators(df, w, margen_atr, hold):
    day, ny_day, asia_day, tr_day = _daily_blocks(df)

    # Solo jornadas CERRADAS: shift(1) a nivel diario (ningun dato futuro).
    ny_w_day = ny_day.rolling(w, min_periods=w).sum().shift(1)
    asia_w_day = asia_day.rolling(w, min_periods=w).sum().shift(1)
    atrd_day = tr_day.rolling(20, min_periods=20).mean().shift(1)

    day_series = pd.Series(day, index=df.index)
    ny_w = day_series.map(ny_w_day)
    asia_w = day_series.map(asia_w_day)
    atrd_raw = day_series.map(atrd_day)

    atrd = atrd_raw / df["close"]
    diff = ny_w - asia_w
    threshold = margen_atr * atrd / math.sqrt(w)

    out = pd.DataFrame(index=df.index)
    out["ny_w"] = ny_w
    out["asia_w"] = asia_w
    out["atrd"] = atrd
    out["diff"] = diff
    out["threshold"] = threshold
    out["edge"] = diff - threshold
    return out


def generate_signals(df, w, margen_atr, hold):
    ind = indicators(df, w, margen_atr, hold)
    hour = df.index.hour

    decision_mask = (hour == 16)
    condition = pd.Series(decision_mask, index=df.index) & (ind["edge"] >= 0) & ind["edge"].notna()

    # La decision se toma en la barra de las 16:00; la entrada ocurre en la
    # barra siguiente (20:00 del mismo dia), nunca en la de las 00:00.
    entries = condition.shift(1).fillna(False) & (hour == 20)
    entries = entries.astype(bool)

    # Salida "hold" barras despues de la entrada. Si el desplazamiento cayera
    # justo en la barra de las 00:00, se corre una barra mas (primera barra
    # operable posterior).
    exit_hour = (20 + 4 * hold) % 24
    effective_hold = hold + 1 if exit_hour == 0 else hold

    exits = entries.shift(effective_hold).fillna(False).astype(bool)

    return entries, exits