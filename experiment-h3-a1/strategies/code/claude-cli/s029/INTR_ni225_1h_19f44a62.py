import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ref": (6, 11, "int"),
    "hora_entrada": (10, 15, "int"),
    "hora_salida": (13, 20, "int"),
    "u": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, hora_ref, hora_entrada, hora_salida, u, n_atr):
    idx = df.index
    hours = idx.hour

    atr = _atr(df, n_atr)

    # Cierre de referencia: último cierre visto en la hora_ref de cada día,
    # propagado hacia adelante dentro del mismo día (sin usar futuro).
    is_ref_hour = pd.Series(hours == hora_ref, index=idx)
    ref_close_raw = df["close"].where(is_ref_hour)
    day = idx.normalize()
    ref_close = ref_close_raw.groupby(day).ffill()
    # antes de que aparezca la hora_ref en el día, no hay referencia valida
    ref_seen = is_ref_hour.groupby(day).cummax()
    ref_close = ref_close.where(ref_seen)

    # Retorno acumulado desde la hora de referencia hasta la barra actual (cerrada)
    ret_acum = (df["close"] - ref_close) / ref_close

    umbral_atr = -u * (atr / ref_close)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["ref_close"] = ref_close
    out["ret_acum"] = ret_acum
    out["umbral_atr"] = umbral_atr
    out["hour"] = hours
    return out


def generate_signals(df, hora_ref, hora_entrada, hora_salida, u, n_atr):
    ind = indicators(df, hora_ref, hora_entrada, hora_salida, u, n_atr)
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    is_entry_hour = pd.Series(hours == hora_entrada, index=idx)
    is_exit_hour = pd.Series(hours == hora_salida, index=idx)

    condicion_debilidad = (ind["ret_acum"] < 0) & (ind["ret_acum"] < ind["umbral_atr"])
    condicion_debilidad = condicion_debilidad.fillna(False)

    entries = (is_entry_hour & condicion_debilidad).fillna(False)

    # Salida por hora fija (apertura americana)
    salida_horaria = is_exit_hour.fillna(False)

    # Salida anticipada: close supera el nivel del cierre de referencia
    ref_close_ffill = ind["ref_close"]
    salida_recuperacion = (df["close"] > ref_close_ffill).fillna(False)

    exits = (salida_horaria | salida_recuperacion) & ref_close_ffill.notna()

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits