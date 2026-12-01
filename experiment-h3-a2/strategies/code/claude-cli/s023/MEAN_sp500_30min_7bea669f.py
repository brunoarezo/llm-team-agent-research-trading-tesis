import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 16, "int"),
    "umbral_caida": (-3.0, -0.1, "float"),
    "tercio_umbral": (0.15, 0.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_entrada, umbral_caida, tercio_umbral, hold_bars):
    idx = df.index
    day = idx.normalize()

    # Apertura del día: valor fijo tomado de la primera barra del día
    # (ya cerrada en el momento en que se usa, no hay fuga de futuro).
    day_open = df.groupby(day)["open"].transform("first")

    # Retorno acumulado del día hasta la barra actual (incluida).
    cum_return = (df["close"] / day_open) - 1.0

    # Máximo y mínimo del día hasta la barra actual (incluida): solo pasado.
    expanding_high = df.groupby(day)["high"].cummax()
    expanding_low = df.groupby(day)["low"].cummin()

    rango = expanding_high - expanding_low
    denom = rango.to_numpy()
    close_arr = df["close"].to_numpy()
    low_arr = expanding_low.to_numpy()

    rango_position = np.where(
        denom > 0,
        (close_arr - low_arr) / np.where(denom > 0, denom, 1.0),
        0.5,
    )
    rango_position = pd.Series(rango_position, index=idx)

    # Marca de "última hora": barras cuya hora de cierre coincide con hora_entrada.
    hour_arr = idx.hour
    es_hora_entrada = pd.Series(
        (hour_arr == hora_entrada).astype(float), index=idx
    )

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "cum_return": cum_return,
            "expanding_high": expanding_high,
            "expanding_low": expanding_low,
            "rango_position": rango_position,
            "es_hora_entrada": es_hora_entrada,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, umbral_caida, tercio_umbral, hold_bars):
    ind = indicators(df, hora_entrada, umbral_caida, tercio_umbral, hold_bars)

    umbral_caida_frac = umbral_caida / 100.0

    raw_entry = (
        (ind["es_hora_entrada"] > 0.5)
        & (ind["cum_return"] < umbral_caida_frac)
        & (ind["rango_position"] <= tercio_umbral)
    )
    raw_entry = raw_entry.fillna(False).to_numpy()

    close_arr = df["close"].to_numpy()
    high_ref_arr = ind["expanding_high"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_level = high_ref_arr[i]
        else:
            bars_held += 1
            recovered = close_arr[i] > entry_level
            reached_hold = bars_held >= hold_bars
            if recovered or reached_hold:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s