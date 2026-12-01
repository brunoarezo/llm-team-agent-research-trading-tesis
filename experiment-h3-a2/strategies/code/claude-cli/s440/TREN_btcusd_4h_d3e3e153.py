import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hwm_window": (60, 600, "int"),
    "vol_window": (20, 150, "int"),
    "entry_dd_vol": (0.3, 2.0, "float"),
    "exit_dd_vol": (2.0, 6.0, "float"),
    "hwm_fresh_bars": (30, 300, "int"),
}


def indicators(df, hwm_window, vol_window, entry_dd_vol, exit_dd_vol, hwm_fresh_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(vol_window, min_periods=vol_window).std()

    hwm = close.rolling(hwm_window, min_periods=1).max()

    def argmax_recent(x):
        return float(np.argmax(x.values))

    hwm_age = close.rolling(hwm_window, min_periods=1).apply(
        lambda x: (len(x) - 1) - np.argmax(x.values), raw=False
    )

    dd = (hwm - close) / (hwm * sigma)

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["hwm"] = hwm
    out["hwm_age"] = hwm_age
    out["dd"] = dd
    return out


def generate_signals(df, hwm_window, vol_window, entry_dd_vol, exit_dd_vol, hwm_fresh_bars):
    ind = indicators(df, hwm_window, vol_window, entry_dd_vol, exit_dd_vol, hwm_fresh_bars)

    dd = ind["dd"]
    hwm_age = ind["hwm_age"]

    valid = dd.notna()

    fresh = hwm_age <= hwm_fresh_bars

    entries = valid & fresh & (dd < entry_dd_vol)
    exits = valid & (dd > exit_dd_vol)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits