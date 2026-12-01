import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.3, 2.2, "float"),
    "n": (10, 80, "int"),
    "H": (2, 10, "int"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, k, n, H):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ref = close.rolling(window=n, min_periods=n).median().shift(1)
    atr20 = _atr(df, 20).shift(1)

    rng = (high - low)
    range_pos = (close - low) / rng.replace(0, np.nan)

    concession = (ref - close) / atr20.replace(0, np.nan)

    is_midnight = df.index.hour == 0

    out = pd.DataFrame({
        "ref": ref,
        "atr20": atr20,
        "range_pos": range_pos,
        "concession_atr": concession,
        "is_midnight": is_midnight.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, k, n, H):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ref = close.rolling(window=n, min_periods=n).median().shift(1)
    atr20 = _atr(df, 20).shift(1)

    rng = (high - low)
    range_pos = (close - low) / rng.replace(0, np.nan)

    is_midnight = pd.Series(df.index.hour == 0, index=df.index)

    cond_concession = (ref - close) >= (k * atr20)
    cond_range = range_pos >= 0.25

    entries_raw = cond_concession & cond_range & (~is_midnight)
    entries_raw = entries_raw.fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    low_arr = low.values
    ref_arr = ref.values
    is_mid_arr = is_midnight.values

    # recompute rolling median of close for current bar (not shifted) for exit condition
    ref_now = close.rolling(window=n, min_periods=n).median().values

    pending_exit = False

    i = 0
    while i < n_bars:
        if not in_position:
            if entries_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_arr[i]
                entry_atr = atr20.values[i] if not np.isnan(atr20.values[i]) else np.nan
        else:
            bars_since = i - entry_idx
            cond_recover = (not np.isnan(ref_now[i])) and (close_arr[i] >= ref_now[i])
            cond_time = bars_since >= H
            cond_invalid = (not np.isnan(entry_atr)) and (close_arr[i] < (entry_low - 1.0 * entry_atr))

            trigger = cond_recover or cond_time or cond_invalid

            if trigger:
                if is_mid_arr[i]:
                    # defer exit to next operable bar's close
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_low = np.nan
                    entry_atr = np.nan
            elif pending_exit and not is_mid_arr[i]:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                pending_exit = False
        i += 1

    return entries, exits