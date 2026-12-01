import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 6, "int"),      # 0=lunes ... 6=domingo (día de la barra de entrada)
    "hora_entrada": (0, 23, "int"),    # hora aproximada de la barra de entrada (se ajusta a la hora real de barra 4h más cercana)
    "n_ma": (10, 100, "int"),          # periodo de la media móvil de filtro de tendencia
    "hold_bars": (2, 10, "int"),       # nº de barras 4h que se mantiene la posición
    "stop_atr": (1.0, 5.0, "float"),   # múltiplo de ATR(14) para el stop de protección
}


def _hora_valida(df, hora_entrada):
    # Ajusta hora_entrada a la hora de barra 4h realmente presente en el índice,
    # evitando que un valor de parámetro "entre las barras" anule la señal.
    horas_presentes = np.unique(df.index.hour)
    if len(horas_presentes) == 0:
        return hora_entrada
    idx = np.argmin(np.abs(horas_presentes.astype(int) - int(hora_entrada)))
    return int(horas_presentes[idx])


def indicators(df, dia_entrada, hora_entrada, n_ma, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(n_ma, min_periods=n_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    hora_valida = _hora_valida(df, hora_entrada)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    ventana_evento = ((dow == dia_entrada) & (hour == hora_valida)).astype(int)
    filtro_tendencia = (close - sma)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr14": atr,
            "close_menos_sma": filtro_tendencia,
            "ventana_evento": ventana_evento,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_ma, hold_bars, stop_atr):
    ind = indicators(df, dia_entrada, hora_entrada, n_ma, hold_bars, stop_atr)

    close = df["close"].values
    sma = ind["sma"].values
    atr = ind["atr14"].values
    ventana_evento = ind["ventana_evento"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Señal base: barra del día/hora del evento semanal, con filtro de tendencia
    # (close por encima de la media móvil) y datos suficientes para sma/atr.
    base_entry = (
        ventana_evento
        & (close > sma)
        & ~np.isnan(sma)
        & ~np.isnan(atr)
    )

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if base_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            stop_price = entry_price - stop_atr * atr[i] if not np.isnan(atr[i]) else -np.inf
            hit_stop = close[i] < stop_price
            hit_time = bars_held >= hold_bars

            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits