import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_vol": (10, 200, "int"),
    "mult": (1.0, 4.0, "float"),
    "hold": (3, 24, "int"),
}


def _median_by_broker_hour(volume, hour, w_vol):
    """Mediana de volume sobre las ultimas w_vol barras YA CERRADAS de la
    misma hora de broker. No usa informacion de la barra actual ni futura."""
    med = pd.Series(np.nan, index=volume.index, dtype=float)
    for h in np.unique(hour):
        mask = hour == h
        sub = volume[mask]
        med_sub = sub.shift(1).rolling(window=w_vol, min_periods=w_vol).median()
        med.loc[mask] = med_sub
    return med


def indicators(df, w_vol, mult, hold):
    hour = df.index.hour.to_numpy()
    med_v = _median_by_broker_hour(df["volume"], hour, w_vol)
    shock_ratio = df["volume"] / med_v
    body = df["close"] - df["open"]

    out = pd.DataFrame(index=df.index)
    out["broker_hour"] = hour
    out["median_volume_same_hour"] = med_v
    out["shock_ratio"] = shock_ratio
    out["body"] = body
    out["threshold_mult"] = mult
    out["hold_bars"] = hold
    return out


def generate_signals(df, w_vol, mult, hold):
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    low = df["low"].to_numpy()
    volume = df["volume"]
    hour = df.index.hour.to_numpy()

    med_v = _median_by_broker_hour(volume, hour, w_vol).to_numpy()
    vol = volume.to_numpy()

    shock = np.zeros(len(df), dtype=bool)
    valid = ~np.isnan(med_v)
    shock[valid] = vol[valid] >= mult * med_v[valid]

    bullish = close > open_
    hour_ok = hour != 0

    raw_entry = shock & bullish & hour_ok

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_low = None
    bars_since_entry = 0
    pending_exit = False

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            is_hour0 = hour[i] == 0
            stop_hit = close[i] < entry_low
            time_exit = bars_since_entry >= hold
            trigger = pending_exit or stop_hit or time_exit

            if trigger and not is_hour0:
                exits[i] = True
                in_pos = False
                pending_exit = False
            elif trigger:
                pending_exit = True

        if not in_pos:
            if raw_entry[i]:
                entries[i] = True
                in_pos = True
                entry_low = low[i]
                bars_since_entry = 0
                pending_exit = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits