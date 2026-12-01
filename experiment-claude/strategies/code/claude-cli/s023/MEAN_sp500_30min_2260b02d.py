import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ini": (10.0, 15.0, "float"),
    "ventana_horas": (1.0, 6.0, "float"),
    "n_rachas": (2, 6, "int"),
    "hold_bars": (2, 10, "int"),
    "pct_rango": (0.15, 0.5, "float"),
}


def indicators(df, hora_ini, ventana_horas, n_rachas, hold_bars, pct_rango):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour_decimal = df.index.hour + df.index.minute / 60.0
    hour_decimal = pd.Series(hour_decimal, index=df.index)

    rango = (high - low).replace(0.0, np.nan)
    pos_in_range = (close - low) / rango

    closes = close.values
    n = len(closes)
    down_streak = np.zeros(n)
    for i in range(1, n):
        if closes[i] < closes[i - 1]:
            down_streak[i] = down_streak[i - 1] + 1
        else:
            down_streak[i] = 0.0
    down_streak = pd.Series(down_streak, index=df.index)

    return pd.DataFrame(
        {
            "hour_decimal": hour_decimal,
            "pos_in_range": pos_in_range,
            "down_streak": down_streak,
        },
        index=df.index,
    )


def generate_signals(df, hora_ini, ventana_horas, n_rachas, hold_bars, pct_rango):
    ind = indicators(df, hora_ini, ventana_horas, n_rachas, hold_bars, pct_rango)
    high = df["high"]
    close = df["close"]

    en_ventana = (ind["hour_decimal"] >= hora_ini) & (
        ind["hour_decimal"] < hora_ini + ventana_horas
    )
    racha_bajista = ind["down_streak"] >= n_rachas
    tercio_inferior = ind["pos_in_range"] <= pct_rango

    condicion_entrada = (en_ventana & racha_bajista & tercio_inferior).fillna(False)

    n = len(df)
    cond = condicion_entrada.values
    highs = high.values
    closes = close.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    hold_counter = 0

    for i in range(n):
        if in_position:
            hold_counter += 1
            if closes[i] > entry_high or hold_counter >= hold_bars:
                exits_out[i] = True
                in_position = False

        if not in_position and cond[i]:
            entries_out[i] = True
            in_position = True
            entry_high = highs[i]
            hold_counter = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits