import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mom": (5, 40, "int"),
    "win_vol": (10, 60, "int"),
    "pct_vol_max": (0.50, 0.95, "float"),
    "k_atr": (1.0, 5.0, "float"),
    "vol_lookback": (200, 800, "int"),
}


def indicators(df, n_mom, win_vol, pct_vol_max, k_atr, vol_lookback):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=win_vol, min_periods=win_vol).std()

    vol_percentile_rank = realized_vol.rolling(
        window=vol_lookback, min_periods=win_vol
    ).apply(
        lambda x: (x < x[-1]).sum() / len(x) if len(x) > 0 else np.nan,
        raw=True,
    )

    momentum = close - close.shift(n_mom)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_percentile_rank"] = vol_percentile_rank
    out["momentum"] = momentum
    out["close_shifted"] = close.shift(n_mom)

    return out


def generate_signals(df, n_mom, win_vol, pct_vol_max, k_atr, vol_lookback):
    close = df["close"]
    ind = indicators(df, n_mom, win_vol, pct_vol_max, k_atr, vol_lookback)

    realized_vol = ind["realized_vol"]
    vol_percentile_rank = ind["vol_percentile_rank"]
    momentum_positive = close > ind["close_shifted"]
    momentum_negative = close < ind["close_shifted"]

    vol_regime_ok = vol_percentile_rank < pct_vol_max

    entries = momentum_positive & vol_regime_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = -np.inf

    close_vals = close.values
    vol_vals = realized_vol.values
    entries_vals = entries.values
    mom_neg_vals = momentum_negative.fillna(False).values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                running_max_close = close_vals[i]
        else:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            vol_i = vol_vals[i]
            exit_signal = False

            if not np.isnan(vol_i):
                threshold = running_max_close - k_atr * vol_i * running_max_close
                if close_vals[i] < threshold:
                    exit_signal = True

            if mom_neg_vals[i]:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf

    return entries, exits