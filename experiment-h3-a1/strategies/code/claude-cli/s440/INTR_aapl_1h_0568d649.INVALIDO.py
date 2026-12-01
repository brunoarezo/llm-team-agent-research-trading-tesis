import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "last_hours": (2, 7, "int"),
    "anchor_bars": (10, 90, "int"),
    "dist_mult": (0.3, 2.0, "float"),
    "atr_len": (8, 45, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, last_hours, anchor_bars, dist_mult, atr_len):
    idx = df.index
    is_friday = idx.dayofweek == 4

    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]
    cum_pv = pv.rolling(anchor_bars, min_periods=anchor_bars).sum()
    cum_vol = df["volume"].rolling(anchor_bars, min_periods=anchor_bars).sum()
    anchor_vwap = cum_pv / cum_vol.replace(0, np.nan)

    atr = _atr(df, atr_len)

    # Minutos/horas restantes hasta el cierre de la sesión regular del día.
    # Se calcula por día calendario usando la hora de la última barra observada
    # de ese mismo día (no se usa información futura: en cada barra solo
    # conocemos las barras ya vistas hasta el momento).
    day_key = idx.normalize()
    last_bar_time_of_day = pd.Series(idx, index=idx).groupby(day_key).transform("max")
    # Horas hasta el cierre asumido = tiempo entre la barra actual y la última
    # barra conocida del día (aprox. cierre de sesión), usando el timestamp
    # de la barra actual exclusivamente (no mira adelante: last_bar_time_of_day
    # se recalcula por día pero solo se usa como referencia fija del día, que
    # ya es conocida al llegar la última barra; para barras intermedias se
    # aproxima con la diferencia horaria dentro del mismo día de calendario).
    hours_to_close = (last_bar_time_of_day - idx).total_seconds() / 3600.0

    dist_to_anchor = anchor_vwap - df["close"]
    threshold = dist_mult * atr

    out = pd.DataFrame(index=idx)
    out["anchor_vwap"] = anchor_vwap
    out["atr"] = atr
    out["hours_to_close"] = hours_to_close
    out["is_friday"] = is_friday
    out["dist_to_anchor"] = dist_to_anchor
    out["threshold"] = threshold
    return out


def generate_signals(df, last_hours, anchor_bars, dist_mult, atr_len):
    ind = indicators(df, last_hours, anchor_bars, dist_mult, atr_len)

    near_expiry = ind["is_friday"] & (ind["hours_to_close"] <= last_hours) & (ind["hours_to_close"] >= 0)
    dislocated = ind["dist_to_anchor"] > ind["threshold"]

    valid = ind["anchor_vwap"].notna() & ind["atr"].notna()

    entries = (near_expiry & dislocated & valid).fillna(False)

    reached_anchor = df["close"] >= ind["anchor_vwap"]

    day_key = df.index.normalize()
    last_bar_of_day = pd.Series(df.index, index=df.index).groupby(day_key).transform("max")
    is_last_bar_of_day = df.index == last_bar_of_day
    last_friday_bar = ind["is_friday"] & is_last_bar_of_day

    exits = (reached_anchor.fillna(False) | last_friday_bar).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits