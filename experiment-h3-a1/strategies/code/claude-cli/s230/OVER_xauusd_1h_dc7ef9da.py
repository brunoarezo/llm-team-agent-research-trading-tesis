import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_us": (17, 22, "int"),
    "umbral_caida": (0.3, 2.5, "float"),
    "periodo_media": (5, 60, "int"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, hora_cierre_us, umbral_caida, periodo_media, hold_bars):
    close = df["close"]

    hora = df.index.hour
    es_cierre_us = (hora == hora_cierre_us)

    ultima_hora_us = close.where(es_cierre_us).ffill()
    referencia_apertura_us = ultima_hora_us.shift(1)
    retorno_sesion_us_pct = (ultima_hora_us / referencia_apertura_us - 1.0) * 100.0

    media_movil = close.rolling(window=periodo_media, min_periods=periodo_media).mean()

    out = pd.DataFrame(index=df.index)
    out["es_cierre_us"] = es_cierre_us
    out["retorno_sesion_us_pct"] = retorno_sesion_us_pct
    out["media_movil"] = media_movil
    out["distancia_media_pct"] = (close - media_movil) / media_movil * 100.0
    return out


def generate_signals(df, hora_cierre_us, umbral_caida, periodo_media, hold_bars):
    ind = indicators(df, hora_cierre_us, umbral_caida, periodo_media, hold_bars)

    close = df["close"]
    dia_semana = df.index.dayofweek  # 0=lunes ... 4=viernes
    es_dia_habil = dia_semana <= 4

    no_liquidacion = ind["retorno_sesion_us_pct"] > -umbral_caida
    sobre_media = close > ind["media_movil"]

    entries = (
        ind["es_cierre_us"]
        & es_dia_habil
        & no_liquidacion
        & sobre_media
        & ind["media_movil"].notna()
    ).fillna(False)

    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits