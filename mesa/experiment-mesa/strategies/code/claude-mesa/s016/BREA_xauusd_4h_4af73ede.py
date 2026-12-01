import numpy as np
import pandas as pd

PARAM_SPACE = {
    "buf": (0.15, 0.80, "float"),
    "na": (10, 80, "int"),
    "hold": (6, 18, "int"),
}


def _broker_hour(idx):
    return idx.hour


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _nivel_series(df):
    hour = _broker_hour(df.index)
    day = df.index.normalize()
    is_level_bar = pd.Series(np.isin(hour, [0, 4, 8]), index=df.index)
    level_component = df["high"].where(is_level_bar)

    def _ffill_cummax(s):
        return s.ffill().cummax()

    nivel = level_component.groupby(day).transform(_ffill_cummax)
    return nivel


def indicators(df, buf, na, hold):
    tr = _true_range(df)
    atr = tr.rolling(na).mean().shift(1)
    nivel = _nivel_series(df)
    threshold = nivel + buf * atr

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["atr"] = atr
    out["threshold"] = threshold
    out["true_range"] = tr
    return out


def generate_signals(df, buf, na, hold):
    ind = indicators(df, buf, na, hold)
    nivel = ind["nivel"]
    atr = ind["atr"]
    threshold = ind["threshold"]

    hour = _broker_hour(df.index)
    is_candidate = np.isin(hour, [12, 16])
    is_zero_hour = hour == 0

    close = df["close"].to_numpy()
    nivel_arr = nivel.to_numpy()
    threshold_arr = threshold.to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # hold must be an exact multiple of the 6 bars-per-broker-day cycle
    hold_bars = int(round(hold / 6.0)) * 6
    if hold_bars < 6:
        hold_bars = 6

    in_position = False
    entry_idx = -1
    entry_nivel = np.nan
    exit_target_idx = -1

    for i in range(n):
        if not in_position:
            if (
                is_candidate[i]
                and not np.isnan(threshold_arr[i])
                and not np.isnan(atr_arr[i])
                and not np.isnan(nivel_arr[i])
                and close[i] > threshold_arr[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_nivel = nivel_arr[i]
                exit_target_idx = i + hold_bars
        else:
            if not is_zero_hour[i]:
                cond_clock = i >= exit_target_idx
                cond_invalid = close[i] < entry_nivel
                if cond_clock or cond_invalid:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_nivel = np.nan
                    exit_target_idx = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s