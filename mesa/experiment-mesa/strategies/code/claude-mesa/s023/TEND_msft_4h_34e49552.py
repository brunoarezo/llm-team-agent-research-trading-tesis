import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g": (0.0, 1.5, "float"),
    "h": (3, 6, "int"),
}


def _session_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, g, h):
    hour = _session_hour(df)
    close = df["close"]
    low = df["low"]

    ret = close.pct_change()
    sigma_b = ret.rolling(120, min_periods=120).std()

    is_morning = (hour == 16)

    prev_close_contado = close.shift(1).where(is_morning)
    prev_close_contado = prev_close_contado.ffill().where(is_morning)

    gap = pd.Series(np.nan, index=df.index)
    gap[is_morning] = close[is_morning] / prev_close_contado[is_morning] - 1.0

    not_filled = pd.Series(False, index=df.index)
    not_filled[is_morning] = low[is_morning] > prev_close_contado[is_morning]

    threshold = g * sigma_b

    out = pd.DataFrame(index=df.index)
    out["is_morning"] = is_morning
    out["sigma_b"] = sigma_b
    out["prev_close_contado"] = prev_close_contado
    out["gap"] = gap
    out["threshold"] = threshold
    out["not_filled"] = not_filled
    return out


def generate_signals(df, g, h):
    ind = indicators(df, g, h)
    hour = _session_hour(df)
    is_morning = ind["is_morning"]

    gap = ind["gap"]
    threshold = ind["threshold"]
    not_filled = ind["not_filled"]
    prev_close_contado = ind["prev_close_contado"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = is_morning & (gap >= threshold) & not_filled & gap.notna() & threshold.notna()

    in_position = False
    bars_since_entry = 0
    entry_ref_close = np.nan

    idx = df.index
    entry_cond_arr = entry_cond.to_numpy()
    is_morning_arr = is_morning.to_numpy()
    close_arr = close.to_numpy()
    prev_close_arr = prev_close_contado.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if is_morning_arr[i]:
                bars_since_entry += 1
                broke = close_arr[i] < entry_ref_close
                time_up = bars_since_entry >= h
                if broke or time_up:
                    exits_arr[i] = True
                    in_position = False
        if not in_position:
            if not exits_arr[i] and entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_since_entry = 0
                entry_ref_close = prev_close_arr[i]

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)
    return entries, exits