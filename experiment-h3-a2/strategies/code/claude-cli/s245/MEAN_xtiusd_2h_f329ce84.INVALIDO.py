import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),          # ventana de la media/desviación de cierres
    "band_k": (1.0, 4.0, "float"),    # nº de desviaciones típicas bajo la media
    "tick_mult": (1.2, 4.0, "float"), # múltiplo de la mediana de volumen de tics
    "hold_max": (3, 30, "int"),       # barras máximas en posición
}


def indicators(df, ma_n, band_k, tick_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = sma - band_k * std

    vol_median = volume.rolling(window=100, min_periods=100).median()
    tick_ratio = volume / vol_median.replace(0, np.nan)

    rng = (high - low).to_numpy(copy=True)
    close_arr = close.to_numpy(copy=True)
    low_arr = low.to_numpy(copy=True)
    range_pos = np.where(rng > 0, (close_arr - low_arr) / np.where(rng > 0, rng, 1.0), 0.5)
    range_pos = pd.Series(range_pos, index=df.index)

    out = pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "vol_median": vol_median,
            "tick_ratio": tick_ratio,
            "range_pos": range_pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, band_k, tick_mult, hold_max):
    ind = indicators(df, ma_n, band_k, tick_mult, hold_max)
    close = df["close"]

    below_band = (close < ind["lower_band"]).to_numpy(copy=True)
    tick_expansion = (ind["tick_ratio"] > tick_mult).to_numpy(copy=True)
    absorption = (ind["range_pos"] > (2.0 / 3.0)).to_numpy(copy=True)
    revert_up = (close > ind["sma"]).to_numpy(copy=True)

    valid = (
        ~np.isnan(ind["lower_band"].to_numpy(copy=True))
        & ~np.isnan(ind["tick_ratio"].to_numpy(copy=True))
        & ~np.isnan(ind["sma"].to_numpy(copy=True))
    )

    raw_entry = below_band & tick_expansion & absorption & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
        else:
            bars_held = i - entry_bar
            if revert_up[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s