import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 6, "int"),      # día de la semana de entrada: 0=lunes ... 6=domingo
    "hora_entrada": (0, 22, "int"),    # hora aproximada de la barra de entrada (se ajusta a las horas realmente presentes en los datos)
    "lookback_bars": (2, 15, "int"),   # nº de barras previas para medir el retorno acumulado
    "hold_bars": (2, 20, "int"),       # nº de barras que se mantiene la posición
}


def _hora_objetivo(df, hora_entrada):
    """Ajusta hora_entrada a la hora realmente presente en el índice del timeframe,
    evitando que el filtro horario nunca coincida por desalineación de offset."""
    horas_disponibles = np.sort(pd.unique(df.index.hour))
    if len(horas_disponibles) == 0:
        return 0
    diffs = np.abs(horas_disponibles.astype(int) - int(hora_entrada))
    return int(horas_disponibles[np.argmin(diffs)])


def indicators(df, dia_entrada, hora_entrada, lookback_bars, hold_bars):
    close = df["close"]

    # retorno logarítmico barra a barra, y acumulado de las lookback_bars barras
    # PREVIAS a la actual (excluye la barra en curso, sin usar información futura)
    log_ret = np.log(close / close.shift(1))
    cum_return_lookback = log_ret.shift(1).rolling(lookback_bars).sum()

    weekday = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    hora_obj = _hora_objetivo(df, hora_entrada)

    out = pd.DataFrame(
        {
            "cum_return_lookback": cum_return_lookback,
            "weekday": weekday,
            "hour": hour,
            "hora_objetivo": float(hora_obj),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, lookback_bars, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, lookback_bars, hold_bars)

    weekday_match = ind["weekday"] == dia_entrada
    hour_match = ind["hour"] == ind["hora_objetivo"]
    tramo_debil = ind["cum_return_lookback"] < 0

    entries = (weekday_match & hour_match & tramo_debil).fillna(False).astype(bool)

    # salida por tiempo: hold_bars barras después de la entrada, sin condición de precio
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + int(hold_bars)
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits