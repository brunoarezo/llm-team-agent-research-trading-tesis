import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 4.0, "float"),
    "vol_win": (30, 200, "int"),
    "mom_len": (10, 60, "int"),
    "exit_len": (5, 30, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, vol_mult, vol_win, mom_len, exit_len, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Mediana de volumen de tics de las vol_win barras previas ya cerradas,
    # excluyendo la barra actual (solo se compara la barra actual contra ella).
    vol_median = volume.rolling(vol_win, min_periods=vol_win).median().shift(1)
    vol_ratio = volume / vol_median
    vol_threshold = vol_mult * vol_median

    rng = (high - low).replace(0.0, np.nan)
    range_pos = (close - low) / rng

    mom_diff = close - close.shift(mom_len)

    # Minimo de low de las exit_len barras previas ya cerradas, excluyendo
    # la barra actual.
    exit_low = low.rolling(exit_len, min_periods=exit_len).min().shift(1)

    out = pd.DataFrame(
        {
            "vol_ratio": vol_ratio,
            "vol_median": vol_median,
            "vol_threshold": vol_threshold,
            "range_pos": range_pos,
            "mom_diff": mom_diff,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_mult, vol_win, mom_len, exit_len, max_hold):
    ind = indicators(df, vol_mult, vol_win, mom_len, exit_len, max_hold)
    close = df["close"]

    entry_cond = (
        (df["volume"] > ind["vol_threshold"])
        & (ind["range_pos"] > 0.66)
        & (close > close.shift(mom_len))
    ).fillna(False)

    entry_arr = entry_cond.to_numpy()
    close_arr = close.to_numpy()
    exit_low_arr = ind["exit_low"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            price_exit = (not np.isnan(exit_low_arr[i])) and close_arr[i] < exit_low_arr[i]
            time_exit = bars_held >= max_hold
            if price_exit or time_exit:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits