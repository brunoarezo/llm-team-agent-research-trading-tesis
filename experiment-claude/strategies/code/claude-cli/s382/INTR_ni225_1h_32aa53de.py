import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_len": (10, 60, "int"),
    "act_frac": (0.3, 0.9, "float"),
    "drop_bars": (1, 6, "int"),
    "trend_len": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, act_len, act_frac, drop_bars, trend_len, hold_bars):
    close = df["close"]
    volume = df["volume"]

    hour = df.index.hour

    vol_median_by_hour = pd.Series(index=df.index, dtype=float)
    for h in np.unique(hour):
        mask = hour == h
        idx = df.index[mask]
        series_h = volume.loc[idx]
        med_h = series_h.shift(1).rolling(act_len, min_periods=max(3, act_len // 3)).median()
        vol_median_by_hour.loc[idx] = med_h.values

    activity_ratio = volume / vol_median_by_hour

    close_drop_ref = close.shift(drop_bars)
    drop_pct = (close - close_drop_ref) / close_drop_ref

    trend_ma = close.rolling(trend_len, min_periods=max(3, trend_len // 3)).mean()

    out = pd.DataFrame(index=df.index)
    out["activity_ratio"] = activity_ratio
    out["drop_pct"] = drop_pct
    out["trend_ma"] = trend_ma
    out["close_drop_ref"] = close_drop_ref
    return out


def generate_signals(df, act_len, act_frac, drop_bars, trend_len, hold_bars):
    close = df["close"]
    ind = indicators(df, act_len, act_frac, drop_bars, trend_len, hold_bars)

    low_activity = ind["activity_ratio"] < act_frac
    dropped = close < ind["close_drop_ref"]
    above_trend = close > ind["trend_ma"]

    valid = ind["activity_ratio"].notna() & ind["close_drop_ref"].notna() & ind["trend_ma"].notna()

    entries_raw = low_activity & dropped & above_trend & valid

    session_date = df.index.normalize()
    next_session_date = pd.Series(session_date, index=df.index).shift(-1)
    is_last_bar_of_session = (next_session_date != pd.Series(session_date, index=df.index)) | next_session_date.isna()
    is_last_bar_of_session = is_last_bar_of_session.fillna(True)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_ref_close = np.nan

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    close_drop_ref_vals = ind["close_drop_ref"].values
    last_bar_vals = is_last_bar_of_session.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = close_vals[i] > entry_ref_close
            timed_out = bars_in_trade >= hold_bars
            forced_close = last_bar_vals[i]
            if recovered or timed_out or forced_close:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_ref_close = np.nan
        else:
            if entries_raw_vals[i] and not last_bar_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_ref_close = close_drop_ref_vals[i]

    return entries, exits