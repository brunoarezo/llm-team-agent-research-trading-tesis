import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_low": (10, 80, "int"),
    "rec_atr": (-1.0, 1.0, "float"),
    "hold": (1, 8, "int"),
}


def indicators(df, k_low, rec_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_abs = tr.rolling(20, min_periods=20).mean()

    # suelo: minimo de los low de las k_low barras CERRADAS anteriores a t
    floor = low.shift(1).rolling(k_low, min_periods=k_low).min()

    broke = low < floor
    threshold = floor + rec_atr * atr_abs
    recovered_ok = close <= threshold

    # primer asalto: el suelo no fue perforado en ninguna de las 3 barras previas
    first_assault = (~broke.shift(1).fillna(False).astype(bool)) & \
                     (~broke.shift(2).fillna(False).astype(bool)) & \
                     (~broke.shift(3).fillna(False).astype(bool))

    out = pd.DataFrame(index=df.index)
    out["atr_abs"] = atr_abs
    out["floor"] = floor
    out["broke"] = broke.astype(float)
    out["threshold"] = threshold
    out["recovered_ok"] = recovered_ok.astype(float)
    out["first_assault"] = first_assault.astype(float)
    return out


def generate_signals(df, k_low, rec_atr, hold):
    ind = indicators(df, k_low, rec_atr, hold)

    hours = df.index.hour
    valid_hour = pd.Series(hours, index=df.index).isin([16, 20]).to_numpy()

    broke = ind["broke"].to_numpy().astype(bool)
    recovered_ok = ind["recovered_ok"].to_numpy().astype(bool)
    first_assault = ind["first_assault"].to_numpy().astype(bool)
    floor_valid = ~ind["floor"].isna().to_numpy()
    atr_valid = ~ind["atr_abs"].isna().to_numpy()

    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    pending_exit = False
    hard_cap_bars = 8

    for i in range(n):
        if not in_position:
            if (
                valid_hour[i]
                and floor_valid[i]
                and atr_valid[i]
                and broke[i]
                and recovered_ok[i]
                and first_assault[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_arr[i]
                pending_exit = False
        else:
            bars_since_entry = i - entry_idx

            if not pending_exit and i > entry_idx:
                time_exit = bars_since_entry >= hold
                invalidation_exit = close_arr[i] < entry_low
                hard_cap_exit = bars_since_entry >= hard_cap_bars
                if time_exit or invalidation_exit or hard_cap_exit:
                    pending_exit = True

            if pending_exit and valid_hour[i] and i > entry_idx:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                pending_exit = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits