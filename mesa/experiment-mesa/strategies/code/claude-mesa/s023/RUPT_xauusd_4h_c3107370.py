import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_high": (20, 60, "int"),
    "conf_atr": (-0.6, 0.3, "float"),
    "hold": (1, 4, "int"),
}

ALLOWED_HOURS = {4, 8, 12, 16}
MAX_HOLD_BARS = 8


def indicators(df, k_high, conf_atr, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr20 = tr.rolling(window=20, min_periods=20).mean()
    atr20_pct = (atr20 / close) * 100.0

    # level: max high de las k_high barras anteriores, sin incluir la actual
    level = high.shift(1).rolling(window=k_high, min_periods=k_high).max()

    broke_high = high > level
    confirm_level = level + conf_atr * atr20_pct
    confirmed_close = close >= confirm_level

    # primer asalto: nivel NO perforado en ninguna de las 3 barras anteriores
    broke_prev1 = broke_high.shift(1).fillna(False)
    broke_prev2 = broke_high.shift(2).fillna(False)
    broke_prev3 = broke_high.shift(3).fillna(False)
    first_assault = ~(broke_prev1.astype(bool) | broke_prev2.astype(bool) | broke_prev3.astype(bool))

    out = pd.DataFrame(index=df.index)
    out["atr20_pct"] = atr20_pct
    out["level"] = level
    out["confirm_level"] = confirm_level
    out["broke_high"] = broke_high
    out["confirmed_close"] = confirmed_close
    out["first_assault"] = first_assault
    out["signal_low"] = low
    return out


def generate_signals(df, k_high, conf_atr, hold):
    ind = indicators(df, k_high, conf_atr, hold)
    n = len(df)

    idx = df.index
    try:
        hours = pd.Index(idx).hour
    except AttributeError:
        hours = pd.Series(idx).dt.hour.values

    operable = pd.Series(np.isin(hours, list(ALLOWED_HOURS)), index=df.index)

    level_valid = ind["level"].notna() & ind["atr20_pct"].notna()

    raw_entry = (
        operable
        & level_valid
        & ind["broke_high"].fillna(False)
        & ind["confirmed_close"].fillna(False)
        & ind["first_assault"].fillna(False)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low_vals = df["low"].values
    high_vals = df["high"].values
    operable_arr = operable.values
    raw_entry_arr = raw_entry.values
    signal_low_arr = ind["signal_low"].values

    in_position = False
    entry_i = -1
    entry_signal_low = np.nan
    entry_cap_high = np.nan

    def next_operable_idx(start_i):
        j = start_i
        while j < n and not operable_arr[j]:
            j += 1
        return j

    i = 0
    while i < n:
        if not in_position:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                entry_signal_low = signal_low_arr[i]
                # tope duro: maximo que alcanza la rejilla declarada (hold max = 4),
                # ligado al horizonte, pero el tope absoluto estructural son 8 barras
                entry_cap_high = min(entry_i + hold, entry_i + MAX_HOLD_BARS)
        else:
            time_exit_i = entry_i + hold
            hard_cap_i = entry_i + MAX_HOLD_BARS

            invalidation = close[i] < entry_signal_low

            exit_now = False
            if invalidation:
                exit_now = True
            elif i >= time_exit_i:
                exit_now = True
            elif i >= hard_cap_i:
                exit_now = True

            if exit_now:
                exit_i = i
                if not operable_arr[exit_i]:
                    exit_i = next_operable_idx(exit_i)
                if exit_i < n:
                    exits.iloc[exit_i] = True
                else:
                    exits.iloc[n - 1] = True
                in_position = False
                entry_i = -1
                entry_signal_low = np.nan
        i += 1

    return entries, exits