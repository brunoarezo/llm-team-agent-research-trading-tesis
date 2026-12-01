import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.02, 0.15, "float"),
    "vol_mult": (1.3, 5.0, "float"),
    "rebound_frac": (0.10, 0.70, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, drop_pct, vol_mult, rebound_frac, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_return = close / open_ - 1.0

    rng = (high - low).replace(0, np.nan)

    # Media de volumen de las 50 barras PREVIAS (shift(1) evita que la propia
    # barra extrema infle su propio promedio y evita usar información futura).
    vol_ma_prev = volume.rolling(50, min_periods=50).mean().shift(1)
    vol_ratio = volume / vol_ma_prev

    # Fracción del rango de la barra recuperada desde el mínimo hasta el cierre.
    rebound = (close - low) / rng

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "vol_ma_prev": vol_ma_prev,
            "vol_ratio": vol_ratio,
            "rebound": rebound,
            "range": rng,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_pct, vol_mult, rebound_frac, hold_max):
    ind = indicators(df, drop_pct, vol_mult, rebound_frac, hold_max)

    entry_mask = (
        (ind["bar_return"] < -drop_pct)
        & (ind["vol_ratio"] > vol_mult)
        & (ind["rebound"] > rebound_frac)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    for i in range(n):
        if not in_position:
            if bool(entry_mask.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high[i]
                entry_low = low[i]
        else:
            bars_held = i - entry_idx
            if (
                close[i] > entry_high
                or close[i] < entry_low
                or bars_held >= hold_max
            ):
                exits.iloc[i] = True
                in_position = False

    return entries, exits