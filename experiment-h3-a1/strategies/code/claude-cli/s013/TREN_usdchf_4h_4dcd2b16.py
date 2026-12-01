import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lb": (100, 400, "int"),
    "n_conf": (5, 40, "int"),
    "n_vol": (10, 60, "int"),
    "p_vol": (0.3, 0.9, "float"),
}


def indicators(df, n_lb, n_conf, n_vol, p_vol):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    momentum = close - close.shift(n_lb)
    roll_max = close.rolling(window=n_conf, min_periods=n_conf).max()
    roll_min = close.rolling(window=n_conf, min_periods=n_conf).min()
    realized_vol = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    def _pct_rank(x):
        last = x[-1]
        return np.mean(x <= last)

    vol_window = 250
    vol_min_periods = max(20, int(vol_window * 0.5))
    vol_percentile = realized_vol.rolling(
        window=vol_window, min_periods=vol_min_periods
    ).apply(_pct_rank, raw=True)

    out = pd.DataFrame(index=df.index)
    out["momentum"] = momentum
    out["roll_max_conf"] = roll_max
    out["roll_min_conf"] = roll_min
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    return out


def generate_signals(df, n_lb, n_conf, n_vol, p_vol):
    ind = indicators(df, n_lb, n_conf, n_vol, p_vol)
    close = df["close"]

    momentum_positive = ind["momentum"] > 0
    new_high = close >= ind["roll_max_conf"]
    low_vol = ind["vol_percentile"] < p_vol

    entries = (momentum_positive & new_high & low_vol).fillna(False)

    momentum_negative = ind["momentum"] < 0
    new_low = close <= ind["roll_min_conf"]

    exits = (momentum_negative | new_low).fillna(False)

    return entries, exits