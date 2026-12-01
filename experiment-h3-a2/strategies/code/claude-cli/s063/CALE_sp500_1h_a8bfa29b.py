import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (20, 100, "int"),
    "atr_n": (5, 30, "int"),
    "vol_max": (1.5, 4.0, "float"),
    "apertura_hora": (13, 15, "int"),
    "cierre_hora": (19, 22, "int"),
}


def _session_range_and_atr(df, atr_n, apertura_hora, cierre_hora):
    idx = df.index
    hours = idx.hour
    dias = idx.normalize()

    en_sesion = (hours >= apertura_hora) & (hours < cierre_hora)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    high_sesion = high.where(en_sesion)
    low_sesion = low.where(en_sesion)
    dias_series = pd.Series(dias, index=idx)

    max_sesion_dia = high_sesion.groupby(dias_series).cummax()
    min_sesion_dia = low_sesion.groupby(dias_series).cummin()
    max_sesion_dia = max_sesion_dia.ffill()
    min_sesion_dia = min_sesion_dia.ffill()

    rango_sesion = max_sesion_dia - min_sesion_dia

    return rango_sesion, atr, en_sesion, hours


def indicators(df, tendencia_n, atr_n, vol_max, apertura_hora, cierre_hora):
    close = df["close"]
    media_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    rango_sesion, atr, en_sesion, hours = _session_range_and_atr(
        df, atr_n, apertura_hora, cierre_hora
    )

    umbral_vol = atr * vol_max

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["rango_sesion"] = rango_sesion
    out["atr"] = atr
    out["umbral_vol"] = umbral_vol
    out["en_sesion"] = en_sesion.astype(float)
    out["hora"] = hours

    return out


def generate_signals(df, tendencia_n, atr_n, vol_max, apertura_hora, cierre_hora):
    close = df["close"]
    ind = indicators(df, tendencia_n, atr_n, vol_max, apertura_hora, cierre_hora)

    hours = ind["hora"].astype(int)

    es_ultima_barra_sesion = (hours == (cierre_hora - 1))
    es_primera_barra_reapertura = (hours == apertura_hora)

    filtro_tendencia = close > ind["media_tendencia"]
    filtro_vol = ind["rango_sesion"] <= ind["umbral_vol"]

    entries = es_ultima_barra_sesion & filtro_tendencia & filtro_vol
    exits = es_primera_barra_reapertura

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits