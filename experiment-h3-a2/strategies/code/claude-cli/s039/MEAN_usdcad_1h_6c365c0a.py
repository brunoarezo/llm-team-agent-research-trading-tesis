import numpy as np
import pandas as pd

PARAM_SPACE = {
    "q": (0.05, 0.45, "float"),          # fraccion del rango de la barra que define "cierre pegado al minimo"
    "n_down": (1, 8, "int"),             # barras consecutivas con cierre por debajo del cierre previo
    "atr_n": (10, 60, "int"),            # ventana para la mediana de rango verdadero (referencia de dislocacion)
    "range_mult": (0.8, 1.5, "float"),   # multiplicador sobre la mediana de rango que exige la barra de entrada
    "hold_bars": (2, 48, "int"),         # barras maximas en posicion antes de salir por tiempo
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _down_streak(close):
    is_down = close < close.shift(1)
    is_down = is_down.fillna(False)
    grp = (~is_down).cumsum()
    streak = is_down.groupby(grp).cumcount()
    streak = streak.where(is_down, 0)
    return streak.astype(int)


def indicators(df, q, n_down, atr_n, range_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    # mediana de rango calculada solo con barras pasadas ya cerradas (shift antes del rolling)
    median_range_past = tr.shift(1).rolling(atr_n, min_periods=atr_n).median()

    bar_range = high - low
    close_pos_ratio = (close - low) / bar_range.replace(0, np.nan)

    down_streak = _down_streak(close)

    bar_mid = (high + low) / 2.0

    dislocation_ratio = tr / median_range_past

    out = pd.DataFrame(
        {
            "true_range": tr,
            "median_range_past": median_range_past,
            "close_pos_ratio": close_pos_ratio,
            "down_streak": down_streak,
            "bar_mid": bar_mid,
            "dislocation_ratio": dislocation_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, q, n_down, atr_n, range_mult, hold_bars):
    ind = indicators(df, q, n_down, atr_n, range_mult, hold_bars)

    close = df["close"]

    raw_entry = (
        (ind["close_pos_ratio"] < q)
        & (ind["down_streak"] >= n_down)
        & (ind["true_range"] > range_mult * ind["median_range_past"])
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    mid_vals = ind["bar_mid"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    entry_mid = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > entry_mid or bars_in_trade >= hold_bars:
                exits[i] = True
                in_position = False
                entry_mid = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_mid = mid_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits