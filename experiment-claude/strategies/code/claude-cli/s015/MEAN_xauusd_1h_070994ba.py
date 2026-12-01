import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 12, "int"),
    "z": (1.0, 3.0, "float"),
    "h": (4, 12, "int"),
    "vol_window": (20, 90, "int"),
}

DECISION_HOUR = 15   # barra que cierra a las 15:00 UTC (fixing vespertino LBMA)
NY_CLOSE_HOUR = 21   # barra que cierra en la franja 20:00-21:00 UTC (cierre NY)


def _decision_mask(df):
    return df.index.hour == DECISION_HOUR


def indicators(df, k, z, h, vol_window):
    close = df["close"]

    cumret_k = close / close.shift(k) - 1.0

    mask = _decision_mask(df)
    decision_series = cumret_k.where(mask)
    decision_only = decision_series.dropna()

    std_decisions = decision_only.shift(1).rolling(
        window=vol_window, min_periods=max(5, vol_window // 3)
    ).std()

    std_full = std_decisions.reindex(df.index).ffill()

    zscore = cumret_k / std_full.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["cumret_k"] = cumret_k
    out["std_k"] = std_full
    out["zscore"] = zscore
    out["decision_flag"] = mask.astype(float)
    return out


def generate_signals(df, k, z, h, vol_window):
    ind = indicators(df, k, z, h, vol_window)
    close = df["close"].to_numpy()
    cumret_k = ind["cumret_k"].to_numpy()
    std_full = ind["std_k"].to_numpy()
    mask = _decision_mask(df)
    hours = df.index.hour
    dates = df.index.date

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_std = np.nan
    entry_date = None
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if mask[i] and not math.isnan(cumret_k[i]) and not math.isnan(std_full[i]):
                threshold = z * std_full[i]
                if cumret_k[i] < 0.0 and abs(cumret_k[i]) > threshold:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    entry_std = std_full[i]
                    entry_date = dates[i]
                    bars_since_entry = 0
        else:
            bars_since_entry += 1
            ret_since_entry = close[i] / entry_price - 1.0

            exit_ny_close = (hours[i] == NY_CLOSE_HOUR) and (dates[i] == entry_date)
            exit_profit = (not math.isnan(entry_std)) and (
                ret_since_entry > (z / 2.0) * entry_std
            )
            exit_time = bars_since_entry >= h

            if exit_ny_close or exit_profit or exit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_std = np.nan
                entry_date = None
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits