import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (3, 12, "int"),
    "bloque_horas": (2, 6, "int"),
    "umbral_atr": (0.5, 3.0, "float"),
    "atr_len": (12, 72, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, bloque_horas, umbral_atr, atr_len):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    close_prev = df["close"].shift(1)
    close_lagged = df["close"].shift(bloque_horas)
    desplazamiento = close_prev - close_lagged

    hora = df.index.hour
    dia_semana = df.index.dayofweek

    es_dia_habil = pd.Series(dia_semana < 5, index=df.index)
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)
    hora_salida = (hora_entrada + bloque_horas) % 24
    es_hora_salida = pd.Series(hora == hora_salida, index=df.index)

    filtro_impulso = desplazamiento <= (umbral_atr * atr)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["desplazamiento"] = desplazamiento
    out["umbral_dist"] = umbral_atr * atr
    out["es_dia_habil"] = es_dia_habil
    out["es_hora_entrada"] = es_hora_entrada
    out["es_hora_salida"] = es_hora_salida
    out["filtro_impulso"] = filtro_impulso

    return out


def generate_signals(df, hora_entrada, bloque_horas, umbral_atr, atr_len):
    ind = indicators(df, hora_entrada, bloque_horas, umbral_atr, atr_len)

    entries = (
        ind["es_dia_habil"]
        & ind["es_hora_entrada"]
        & ind["filtro_impulso"]
        & ind["atr"].notna()
        & ind["desplazamiento"].notna()
    )

    exits = ind["es_hora_salida"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits