import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_periodo": (50, 200, "int"),
    "hora_apertura": (20, 28, "int"),
    "horas_mantenimiento": (2, 24, "int"),
}


def indicators(df, sma_periodo, hora_apertura, horas_mantenimiento):
    close = df["close"]

    sma = close.rolling(window=sma_periodo, min_periods=sma_periodo).mean()

    hora_objetivo = hora_apertura % 24
    hora_barra = df.index.hour
    dia_semana = df.index.dayofweek  # lunes=0, martes=1, ...

    es_hora_apertura = (hora_barra == hora_objetivo).astype(float)
    es_dia_valido = np.isin(dia_semana, [0, 1]).astype(float)
    tendencia_alcista = (close > sma).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "hora_barra": hora_barra,
            "dia_semana": dia_semana,
            "es_hora_apertura": es_hora_apertura,
            "es_dia_valido": es_dia_valido,
            "tendencia_alcista": tendencia_alcista,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_periodo, hora_apertura, horas_mantenimiento):
    ind = indicators(df, sma_periodo, hora_apertura, horas_mantenimiento)

    condicion_entrada = (
        (ind["es_hora_apertura"] == 1.0)
        & (ind["es_dia_valido"] == 1.0)
        & (ind["tendencia_alcista"] == 1.0)
    )
    entries = condicion_entrada.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + horas_mantenimiento
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits