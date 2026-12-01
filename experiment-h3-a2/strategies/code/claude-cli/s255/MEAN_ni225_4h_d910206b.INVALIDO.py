import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_umbral": (0.5, 3.0, "float"),
    "k_estab": (0.1, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, gap_umbral, k_estab, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    session_date = df.index.normalize()
    session_date_prev = session_date.to_series(index=df.index).shift(1)
    is_first_bar = (session_date.to_series(index=df.index) != session_date_prev)
    is_first_bar.iloc[0] = False

    prev_session_close = df["close"].shift(1)

    gap = (df["open"] - prev_session_close) / atr_prev.replace(0, np.nan)

    stabilization_level = df["open"] - k_estab * atr_prev
    extended_down = df["close"] - stabilization_level

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["prev_session_close"] = prev_session_close
    out["gap"] = gap
    out["is_first_bar"] = is_first_bar.astype(float)
    out["stabilization_level"] = stabilization_level
    out["extended_down"] = extended_down
    return out


def generate_signals(df, atr_n, gap_umbral, k_estab, hold_bars):
    ind = indicators(df, atr_n, gap_umbral, k_estab, hold_bars)

    gap = ind["gap"]
    is_first_bar = ind["is_first_bar"] > 0.5
    stabilized = ind["extended_down"] >= 0

    raw_entry = is_first_bar & gap.notna() & (gap < -gap_umbral) & stabilized

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = df["close"].to_numpy()
    prev_close_arr = ind["prev_session_close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    in_position = False
    bars_in_trade = 0
    target_close = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = (not np.isnan(target_close)) and (close_arr[i] >= target_close)
            if recovered or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                target_close = np.nan
            continue

        if raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            target_close = prev_close_arr[i]

    return entries, exits