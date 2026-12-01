import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (6, 30, "int"),
    "vol_pct_hi": (55, 85, "int"),
    "contract_bars": (2, 6, "int"),
    "hold_bars": (4, 36, "int"),
}


def _realized_vol(close, vol_lookback):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()


def indicators(df, vol_lookback, vol_pct_hi, contract_bars, hold_bars):
    close = df["close"]
    vol = _realized_vol(close, vol_lookback)

    roll_window = 250
    vol_percentile_rank = vol.rolling(window=roll_window, min_periods=roll_window).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0, raw=False
    )
    vol_median_250 = vol.rolling(window=roll_window, min_periods=roll_window).median()
    vol_hi_threshold = vol.rolling(window=roll_window, min_periods=roll_window).quantile(
        vol_pct_hi / 100.0
    )
    vol_lagged = vol.shift(contract_bars)
    vol_contracting = vol < vol_lagged

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = vol
    out["vol_percentile_rank"] = vol_percentile_rank
    out["vol_median_250"] = vol_median_250
    out["vol_hi_threshold"] = vol_hi_threshold
    out["vol_lagged"] = vol_lagged
    out["vol_contracting"] = vol_contracting
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, vol_lookback, vol_pct_hi, contract_bars, hold_bars):
    ind = indicators(df, vol_lookback, vol_pct_hi, contract_bars, hold_bars)

    is_high_vol = ind["realized_vol"] > ind["vol_hi_threshold"]
    is_contracting = ind["vol_contracting"]

    raw_entry = (is_high_vol & is_contracting).fillna(False)

    valid_data = ind["vol_hi_threshold"].notna() & ind["vol_lagged"].notna()
    raw_entry = raw_entry & valid_data

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    vol_values = ind["realized_vol"].values
    median_values = ind["vol_median_250"].values
    raw_entry_values = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_values[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            cur_vol = vol_values[i]
            cur_median = median_values[i]
            below_median = (
                not np.isnan(cur_vol) and not np.isnan(cur_median) and cur_vol < cur_median
            )
            time_exit = bars_in_position >= hold_bars
            if time_exit or below_median:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits