import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (40, 320, "int"),
    "p": (0.1, 0.6, "float"),
    "hold": (26, 120, "int"),
}

MOM_LOOKBACK = 60
REF_WINDOW = 1000


def indicators(df, n, p, hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=n, min_periods=n).std()

    mom = close - close.shift(MOM_LOOKBACK)

    def rolling_quantile(x):
        if np.isnan(x[-1]):
            return np.nan
        hist = x[:-1]
        hist = hist[~np.isnan(hist)]
        if len(hist) == 0:
            return np.nan
        return (hist < x[-1]).mean()

    vol_rank = vol.rolling(window=REF_WINDOW + 1, min_periods=n + 1).apply(
        rolling_quantile, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["vol"] = vol
    out["vol_rank"] = vol_rank
    out["mom"] = mom
    return out


def generate_signals(df, n, p, hold):
    ind = indicators(df, n, p, hold)
    vol_rank = ind["vol_rank"]
    mom = ind["mom"]
    close = df["close"]

    is_calm = vol_rank < p
    is_advancing = mom > 0

    raw_entry = (is_calm & is_advancing).fillna(False)

    hours = df.index.hour
    is_midnight = hours == 0

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_idx = -1
    hold_end_idx = -1

    i = 0
    while i < n_bars:
        if not position_open:
            if raw_entry.iloc[i]:
                if is_midnight[i]:
                    # defer to next bar if it is 02:00 and condition still holds
                    j = i + 1
                    if j < n_bars and hours[j] == 2 and raw_entry.iloc[j]:
                        entries.iloc[j] = True
                        position_open = True
                        entry_idx = j
                        hold_end_idx = j + hold
                        i = j
                    # else discarded
                else:
                    entries.iloc[i] = True
                    position_open = True
                    entry_idx = i
                    hold_end_idx = i + hold
        else:
            if i >= hold_end_idx:
                target_idx = hold_end_idx
                if target_idx < n_bars:
                    if is_midnight[target_idx]:
                        j = target_idx + 1
                        if j < n_bars:
                            exits.iloc[j] = True
                            position_open = False
                            i = j
                            i += 1
                            continue
                        else:
                            # not enough bars left; exit at last bar
                            exits.iloc[n_bars - 1] = True
                            position_open = False
                    else:
                        exits.iloc[target_idx] = True
                        position_open = False
        i += 1

    return entries, exits