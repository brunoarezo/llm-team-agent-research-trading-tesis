import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (13, 15, "int"),
    "hora_salida": (0, 2, "int"),
    "max_caida": (0.015, 0.05, "float"),
    "atr_n": (5, 30, "int"),
    "vol_max": (0.5, 0.95, "float"),
}


def _session_return(df):
    # Retorno de la sesión japonesa: close respecto al open de la primera
    # barra del día (usando solo información ya cerrada, sin mirar al futuro).
    day = df.index.normalize()
    day_open = df.groupby(day)["open"].transform("first")
    return (df["close"] / day_open) - 1.0


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_cierre, hora_salida, max_caida, atr_n, vol_max):
    out = pd.DataFrame(index=df.index)

    hour = df.index.hour
    day = df.index.normalize()

    # Retorno de la sesión japonesa hasta la barra actual (cerrada).
    sess_ret = _session_return(df)
    out["session_return"] = sess_ret

    # Retorno final de la sesión de cada día, propagado solo dentro de ese
    # mismo día tras cerrarse la última barra de hora_cierre (no usa datos
    # futuros porque el shift avanza el valor ya calculado con barras cerradas
    # a la barra siguiente, dentro del mismo día).
    is_close_bar = (hour == hora_cierre)
    close_bar_ret = sess_ret.where(is_close_bar)
    daily_close_ret = close_bar_ret.groupby(day).transform(
        lambda s: s.ffill()
    )
    out["daily_close_return"] = daily_close_ret

    atr = _atr(df, atr_n)
    out["atr"] = atr

    # Percentil del ATR actual dentro de su propia distribución de 250 barras
    # pasadas (rolling, sin centrar, sin mirar al futuro).
    def _pct_rank(window):
        arr = window.values
        if np.isnan(arr[-1]):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size < 2:
            return np.nan
        return (valid < arr[-1]).sum() / (valid.size - 1) if valid.size > 1 else np.nan

    atr_pct = atr.rolling(250, min_periods=atr_n + 5).apply(_pct_rank, raw=False)
    out["atr_percentile"] = atr_pct

    out["hour"] = hour.astype(float)
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_entry_hour"] = (hour == hora_salida).astype(float)

    return out


def generate_signals(df, hora_cierre, hora_salida, max_caida, atr_n, vol_max):
    ind = indicators(df, hora_cierre, hora_salida, max_caida, atr_n, vol_max)

    hour = df.index.hour

    is_close_bar = hour == hora_cierre
    is_open_bar = hour == hora_salida

    daily_close_ret = ind["daily_close_return"]
    atr_pct = ind["atr_percentile"]

    no_panico = daily_close_ret > -max_caida
    baja_vol = atr_pct < vol_max

    entries = is_close_bar & no_panico.fillna(False) & baja_vol.fillna(False)
    exits = pd.Series(is_open_bar, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits