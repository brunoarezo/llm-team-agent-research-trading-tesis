import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (5, 30, "int"),          # ventana para rango medio y mediana de volumen de referencia
    "r": (0.5, 3.0, "float"),     # multiplo del rango medio que debe superar la mecha inferior
    "pos_thresh": (0.5, 0.9, "float"),  # posicion minima del cierre dentro del rango de la barra (0.667 = tercio superior)
    "hold_max": (3, 40, "int"),   # barras maximas en posicion antes de salir por tiempo
    "vol_mult": (0.5, 2.0, "float"),    # multiplo de la mediana de volumen que debe superar el volumen de la barra
}


def indicators(df, N, r, pos_thresh, hold_max, vol_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    wick = np.minimum(open_, close) - low

    # Referencias calculadas SOLO con barras pasadas (shift antes de rolling) para no
    # contaminar el umbral con la propia barra que se esta evaluando.
    avg_range_prev = rng.shift(1).rolling(N, min_periods=N).mean()
    median_vol_prev = volume.shift(1).rolling(N, min_periods=N).median()

    wick_ratio = wick / avg_range_prev.replace(0.0, np.nan)
    close_pos = (close - low) / rng.replace(0.0, np.nan)
    vol_ratio = volume / median_vol_prev.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "wick": wick,
            "range": rng,
            "avg_range_prev": avg_range_prev,
            "wick_ratio": wick_ratio,
            "close_pos": close_pos,
            "median_vol_prev": median_vol_prev,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, r, pos_thresh, hold_max, vol_mult):
    ind = indicators(df, N, r, pos_thresh, hold_max, vol_mult)

    wick_ratio = ind["wick_ratio"]
    close_pos = ind["close_pos"]
    vol_ratio = ind["vol_ratio"]

    entry_raw = (
        (wick_ratio > r)
        & (close_pos >= pos_thresh)
        & (vol_ratio > vol_mult)
    ).fillna(False).to_numpy()

    high = df["high"].to_numpy()
    n = len(df)

    # fecha de sesion para detectar el ultimo tramo del dia
    dates = df.index.normalize().to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = -np.inf
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            is_last_of_session = (i == n - 1) or (dates[i + 1] != dates[i])
            if (high[i] > entry_high) or (bars_held >= hold_max) or is_last_of_session:
                exits[i] = True
                in_position = False
        else:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                entry_high = high[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits