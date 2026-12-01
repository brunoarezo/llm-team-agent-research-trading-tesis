import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "i_entry": (4, 8, "int"),
    "m": (1, 4, "int"),
    "thr": (0.1, 1.5, "float"),
    "vol_n": (20, 200, "int"),
}


def _session_day(df):
    # jpm no cruza medianoche en este timeframe: la fecha calendario basta
    # como identificador de jornada de broker.
    return pd.Series(df.index.date, index=df.index)


def _effective_m(i_entry, m):
    # Garantiza por construccion m < i_entry (la grilla puede, en teoria,
    # proponer combinaciones donde no se cumpla; se recorta de forma
    # determinista en vez de generar NaN silencioso).
    return int(min(m, max(1, i_entry - 1)))


def _core(df, i_entry, m, thr, vol_n):
    day = _session_day(df)
    grp = df.groupby(day)

    j = grp.cumcount() + 1
    day_size = grp["close"].transform("size")
    valid_day = day_size == 8

    m_eff = _effective_m(i_entry, m)

    # Volatilidad de referencia: desvio estandar de los retornos log de
    # cierre a cierre de las ultimas vol_n barras CERRADAS antes de la
    # primera barra de la jornada en curso. Se fija en j=1 y se propaga
    # (hacia adelante dentro de la misma jornada) para que ninguna barra
    # de la jornada en curso entre en su calculo.
    logret = np.log(df["close"] / df["close"].shift(1))
    rolling_std = logret.rolling(vol_n).std()
    s_raw = rolling_std.shift(1)
    s_day = s_raw.groupby(day).transform("first")

    open1 = grp["open"].transform("first")

    # Close de la barra m, propagado hacia adelante dentro de la jornada
    # (solo se lee en j = i_entry, que ocurre cronologicamente despues de
    # m por construccion, de modo que no hay informacion futura).
    close_m_only = df["close"].where(j == m_eff)
    close_m_ffill = close_m_only.groupby(day).ffill()

    R_m = close_m_ffill / open1 - 1.0
    threshold_level = thr * s_day * math.sqrt(m_eff)

    out = pd.DataFrame(index=df.index)
    out["j"] = j
    out["valid_day"] = valid_day
    out["open1"] = open1
    out["s_day"] = s_day
    out["R_m"] = R_m
    out["threshold_level"] = threshold_level
    out["close"] = df["close"]

    return out, day


def indicators(df, i_entry, m, thr, vol_n):
    out, _ = _core(df, i_entry, m, thr, vol_n)
    return out[["j", "valid_day", "open1", "s_day", "R_m", "threshold_level"]]


def generate_signals(df, i_entry, m, thr, vol_n):
    out, day = _core(df, i_entry, m, thr, vol_n)

    condition_vol = out["s_day"].notna() & (out["s_day"] > 0) & out["R_m"].notna()
    condition1 = out["R_m"] >= out["threshold_level"]
    condition2 = out["close"] > out["open1"]

    entries_raw = (
        out["valid_day"]
        & (out["j"] == i_entry)
        & condition_vol
        & condition1
        & condition2
    )

    day_has_entry = entries_raw.groupby(day).transform("any")
    exits = out["valid_day"] & (out["j"] == 8) & day_has_entry

    entries = entries_raw.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits