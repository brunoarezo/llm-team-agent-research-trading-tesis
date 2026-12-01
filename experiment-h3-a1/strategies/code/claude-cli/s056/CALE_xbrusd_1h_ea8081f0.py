import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (9, 16, "int"),
    "barras_previas": (2, 10, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, barras_previas, hold_bars):
    # Retorno acumulado de las `barras_previas` barras cerradas anteriores
    # (usa solo información pasada, pct_change mira hacia atrás).
    retorno_previo = df["close"].pct_change(periods=barras_previas)

    hora = pd.Series(df.index.hour, index=df.index)
    dia_semana = pd.Series(df.index.dayofweek, index=df.index)  # miércoles = 2

    out = pd.DataFrame(
        {
            "retorno_previo": retorno_previo,
            "hora": hora,
            "dia_semana": dia_semana,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, barras_previas, hold_bars):
    ind = indicators(df, hora_entrada, barras_previas, hold_bars)

    es_miercoles = ind["dia_semana"] == 2
    es_hora_entrada = ind["hora"] == hora_entrada
    retorno_negativo = ind["retorno_previo"] < 0  # NaN inicial -> False, no lookahead

    entries = (es_miercoles & es_hora_entrada & retorno_negativo)
    entries = entries.fillna(False).astype(bool)

    # La salida ocurre `hold_bars` barras después de cada entrada.
    # shift(hold_bars) (positivo) solo mueve información pasada hacia adelante,
    # no introduce datos futuros.
    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits