import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (24, 120, "int"),
    "ratio_actividad": (1.0, 3.0, "float"),
    "dias_norma": (10, 60, "int"),
    "salida_n": (10, 60, "int"),
    "hold_max": (24, 240, "int"),
}


def indicators(df, canal_n, ratio_actividad, dias_norma, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    canal_n = int(canal_n)
    dias_norma = int(dias_norma)
    salida_n = int(salida_n)

    # Máximo de las canal_n barras ANTERIORES (excluye la barra actual)
    channel_high = high.shift(1).rolling(window=canal_n, min_periods=canal_n).max()

    # Mínimo de las salida_n barras ANTERIORES (excluye la barra actual) para el trailing de salida
    channel_low_exit = low.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    # Norma horaria: mediana del volumen de tics para la MISMA hora del día,
    # usando solo las últimas dias_norma ocurrencias pasadas de esa hora (excluye la barra actual)
    hour_of_day = df.index.hour
    min_periods_norma = max(3, dias_norma // 2)
    hourly_median_vol = volume.groupby(hour_of_day).transform(
        lambda s: s.shift(1).rolling(window=dias_norma, min_periods=min_periods_norma).median()
    )

    volume_ratio = volume / hourly_median_vol

    out = pd.DataFrame(
        {
            "channel_high": channel_high,
            "channel_low_exit": channel_low_exit,
            "hourly_median_vol": hourly_median_vol,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_n, ratio_actividad, dias_norma, salida_n, hold_max):
    ind = indicators(df, canal_n, ratio_actividad, dias_norma, salida_n, hold_max)
    close = df["close"]
    hold_max = int(hold_max)

    breakout = close > ind["channel_high"]
    actividad_ok = ind["volume_ratio"] > ratio_actividad
    entries_raw = (breakout & actividad_ok).fillna(False).to_numpy()

    exit_channel = (close < ind["channel_low_exit"]).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_channel[i]:
                exits[i] = True
                in_position = False
                bars_held = 0
            elif bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits