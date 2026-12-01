import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (0, 23, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, entry_hour, exit_hour, vol_mult, vol_n, hold_max):
    """
    Valores continuos intermedios:
      - hour: hora de la barra (0-23)
      - volume: volumen de tics de la barra
      - vol_median_same_hour: mediana móvil del volumen de tics de esa misma
        hora, calculada solo con las vol_n barras anteriores de esa hora
        (sin incluir la barra actual, por eso el shift(1) dentro de cada
        subserie horaria ordenada cronológicamente).
      - vol_ratio: volume / vol_median_same_hour
    """
    hours = df.index.hour
    volume = df["volume"].astype(float)

    vol_median_same_hour = pd.Series(np.nan, index=df.index, dtype=float)
    min_periods = max(3, vol_n // 3)

    for h in range(24):
        mask = hours == h
        if not mask.any():
            continue
        sub = volume[mask]
        # rolling median sobre las barras de esa hora, ordenadas en el
        # tiempo, y shift(1) para excluir la barra actual: solo pasado.
        med = sub.rolling(window=vol_n, min_periods=min_periods).median().shift(1)
        vol_median_same_hour.loc[sub.index] = med.values

    vol_ratio = volume / vol_median_same_hour

    out = pd.DataFrame(
        {
            "hour": hours.astype(float),
            "volume": volume,
            "vol_median_same_hour": vol_median_same_hour,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, exit_hour, vol_mult, vol_n, hold_max):
    ind = indicators(df, entry_hour, exit_hour, vol_mult, vol_n, hold_max)

    hours = df.index.hour.to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()

    raw_entry = (hours == entry_hour) & (vol_ratio > vol_mult)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            is_exit_hour = hours[i] == exit_hour
            if is_exit_hour or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits