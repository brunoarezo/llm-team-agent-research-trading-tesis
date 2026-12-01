import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_mask": (1, 31, "int"),
    "hora_entrada": (2, 14, "int"),
    "dias_lookback": (1, 5, "int"),
    "hold_bars": (1, 3, "int"),
    "umbral_retorno": (-0.01, 0.01, "float"),
}


def _dias_activos_from_mask(dias_mask):
    dias_mask = int(dias_mask)
    dias = [d for d in range(5) if (dias_mask // (2 ** d)) % 2 == 1]
    if not dias:
        dias = [0]
    return dias


def indicators(df, dias_mask, hora_entrada, dias_lookback, hold_bars, umbral_retorno):
    close = df["close"]
    lag_bars = int(dias_lookback) * 12

    close_prev_bar = close.shift(1)
    close_prev_bar_lag = close.shift(1 + lag_bars)
    retorno_sesion_previa = (close_prev_bar - close_prev_bar_lag) / close_prev_bar_lag

    hora = pd.Series(df.index.hour, index=df.index, dtype="int64")
    dia_semana = pd.Series(df.index.dayofweek, index=df.index, dtype="int64")

    out = pd.DataFrame(
        {
            "retorno_sesion_previa": retorno_sesion_previa,
            "hora": hora,
            "dia_semana": dia_semana,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dias_mask, hora_entrada, dias_lookback, hold_bars, umbral_retorno):
    ind = indicators(df, dias_mask, hora_entrada, dias_lookback, hold_bars, umbral_retorno)

    dias_activos = _dias_activos_from_mask(dias_mask)

    ventana_horaria = ind["hora"] == int(hora_entrada)
    dia_valido = ind["dia_semana"].isin(dias_activos)
    retorno_negativo = ind["retorno_sesion_previa"] < float(umbral_retorno)

    entries = (ventana_horaria & dia_valido & retorno_negativo).fillna(False).astype(bool)

    hold = int(hold_bars)
    exits = entries.shift(hold).fillna(False).astype(bool)

    return entries, exits