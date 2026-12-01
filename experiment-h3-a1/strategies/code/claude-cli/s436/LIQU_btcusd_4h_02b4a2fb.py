import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "week_bars": (10, 90, "int"),
    "close_loc_max": (0.1, 1.0, "float"),
    "vol_pctile_max": (20, 100, "int"),
    "hold_bars_after_monday": (1, 20, "int"),
}


def indicators(df, week_bars, close_loc_max, vol_pctile_max, hold_bars_after_monday):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_min_low = low.rolling(window=week_bars, min_periods=week_bars).min()
    roll_max_high = high.rolling(window=week_bars, min_periods=week_bars).max()
    rng = roll_max_high - roll_min_low
    rng_safe = rng.where(rng > 0)
    loc = (close - roll_min_low) / rng_safe

    roll_vol = volume.rolling(window=week_bars, min_periods=week_bars).sum()

    def _causal_pctile(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return (np.sum(valid <= last) / valid.size) * 100.0

    vol_pctile = roll_vol.expanding(min_periods=1).apply(_causal_pctile, raw=True)

    hour = df.index.hour
    dow = df.index.dayofweek

    # Barra propia, sin mirar adelante: ultima barra de 4h del viernes
    # (franja horaria final del dia) y primera barra del lunes.
    friday_last = pd.Series((dow == 4) & (hour >= 20), index=df.index).astype(float)
    monday_first = pd.Series((dow == 0) & (hour < 4), index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "loc": loc,
            "roll_min_low": roll_min_low,
            "roll_max_high": roll_max_high,
            "roll_vol": roll_vol,
            "vol_pctile": vol_pctile,
            "friday_last": friday_last,
            "monday_first": monday_first,
        },
        index=df.index,
    )
    return out


def generate_signals(df, week_bars, close_loc_max, vol_pctile_max, hold_bars_after_monday):
    ind = indicators(df, week_bars, close_loc_max, vol_pctile_max, hold_bars_after_monday)

    valid = ind["loc"].notna() & ind["vol_pctile"].notna()
    entries_raw = (
        (ind["friday_last"] > 0)
        & (ind["loc"] <= close_loc_max)
        & (ind["vol_pctile"] <= vol_pctile_max)
        & valid
    )

    n = len(df)
    close_arr = df["close"].to_numpy()
    stop_low_arr = ind["roll_min_low"].to_numpy()
    dow_arr = df.index.dayofweek.to_numpy()
    entries_raw_arr = entries_raw.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_stop = np.nan
    monday_started = False
    monday_count = 0

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                in_position = True
                entries_out[i] = True
                entry_stop = stop_low_arr[i]
                monday_started = False
                monday_count = 0
        else:
            # Stop estructural: la barra ya cerro por debajo del minimo
            # de la ventana usada para entrar.
            if not np.isnan(entry_stop) and close_arr[i] < entry_stop:
                exits_out[i] = True
                in_position = False
                continue

            if dow_arr[i] == 0:
                monday_started = True

            if monday_started:
                monday_count += 1
                if monday_count >= hold_bars_after_monday:
                    exits_out[i] = True
                    in_position = False

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits