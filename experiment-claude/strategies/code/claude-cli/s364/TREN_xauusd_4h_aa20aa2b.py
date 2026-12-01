import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m_fast": (5, 30, "int"),
    "n_impulse": (10, 60, "int"),
    "p_min": (0.1, 0.4, "float"),
    "p_max": (0.45, 0.8, "float"),
    "h_bars": (5, 40, "int"),
}


def indicators(df, m_fast, n_impulse, p_min, p_max, h_bars):
    close = df["close"]

    ma_fast = close.rolling(window=m_fast, min_periods=m_fast).mean()
    ma_slow = close.rolling(window=3 * m_fast, min_periods=3 * m_fast).mean()

    roll_high = df["high"].rolling(window=n_impulse, min_periods=n_impulse).max()
    roll_low = df["low"].rolling(window=n_impulse, min_periods=n_impulse).min()

    impulse_range = (roll_high - roll_low).replace(0, np.nan)
    retracement = (roll_high - close) / impulse_range

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["impulse_range"] = impulse_range
    out["retracement"] = retracement
    out["trend_up"] = ma_fast > ma_slow
    return out


def generate_signals(df, m_fast, n_impulse, p_min, p_max, h_bars):
    ind = indicators(df, m_fast, n_impulse, p_min, p_max, h_bars)

    trend_up = ind["trend_up"].fillna(False)
    retracement = ind["retracement"]
    roll_high = ind["roll_high"]

    in_depth_band = (retracement >= p_min) & (retracement <= p_max)
    resumption = df["close"] > df["open"]

    entries = (trend_up & in_depth_band & resumption).fillna(False)

    entry_level = roll_high.where(entries).ffill()
    bars_since_entry = pd.Series(np.nan, index=df.index)

    entry_idx = np.where(entries.values)[0]
    bars_counter = np.full(len(df), np.nan)
    last_entry_pos = -1
    for i in range(len(df)):
        if entries.iloc[i]:
            last_entry_pos = i
        if last_entry_pos >= 0:
            bars_counter[i] = i - last_entry_pos
    bars_since_entry = pd.Series(bars_counter, index=df.index)

    target_hit = df["close"] > entry_level
    structural_invalid = retracement > p_max
    time_exit = bars_since_entry >= h_bars

    exits = (target_hit | structural_invalid | time_exit).fillna(False)
    exits = exits & entry_level.notna()

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits