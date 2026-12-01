import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 20, "int"),
    "dur_horas": (1, 6, "int"),
    "q_act": (0.3, 0.9, "float"),
    "n_ref": (5, 40, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_ini, dur_horas, q_act, n_ref, hold_bars):
    hour = df.index.hour
    hour_s = pd.Series(hour, index=df.index)
    in_window = ((hour_s - hora_ini) % 24) < dur_horas

    vol_ref = df.groupby(hour_s)["volume"].transform(
        lambda s: s.shift(1).rolling(n_ref, min_periods=n_ref).mean()
    )

    window_close = df["close"].where(in_window)
    sub_close = window_close.dropna()
    close_min_ref_sub = sub_close.shift(1).rolling(n_ref, min_periods=n_ref).min()
    close_min_ref = close_min_ref_sub.reindex(df.index)

    vol_ratio = df["volume"] / vol_ref

    out = pd.DataFrame(index=df.index)
    out["in_window"] = in_window.astype(float)
    out["vol_ref"] = vol_ref
    out["vol_ratio"] = vol_ratio
    out["close_min_ref"] = close_min_ref
    return out


def generate_signals(df, hora_ini, dur_horas, q_act, n_ref, hold_bars):
    ind = indicators(df, hora_ini, dur_horas, q_act, n_ref, hold_bars)

    in_window = ind["in_window"] > 0.5
    vol_ref = ind["vol_ref"]
    close_min_ref = ind["close_min_ref"]

    cond_low_activity = df["volume"] < (q_act * vol_ref)
    cond_shift = df["close"] < close_min_ref
    cond_entry_raw = (in_window & cond_low_activity & cond_shift).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    volume = df["volume"].to_numpy()
    vol_ref_arr = vol_ref.to_numpy()
    cond_arr = cond_entry_raw.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_high = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            vref_i = vol_ref_arr[i]
            vol_returned = (not np.isnan(vref_i)) and (volume[i] > vref_i)
            time_exit = bars_since_entry >= hold_bars
            price_recovered = close[i] >= entry_high
            if vol_returned or time_exit or price_recovered:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                entry_high = np.nan
                continue
        if not in_position:
            if cond_arr[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                entry_high = high[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits