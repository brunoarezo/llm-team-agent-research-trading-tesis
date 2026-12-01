import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (12, 48, "int"),
    "n_drop": (2, 8, "int"),
    "k_sig": (1.0, 4.0, "float"),
    "n_largo": (200, 1000, "int"),
    "n_ma": (24, 96, "int"),
}


def indicators(df, n_vol, n_drop, k_sig, n_largo, n_ma):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(n_vol, min_periods=n_vol).std()

    cum_ret = np.log(close / close.shift(n_drop))

    vol_median = vol.rolling(n_largo, min_periods=n_largo).median()

    roll_min_ndrop = close.rolling(n_drop, min_periods=n_drop).min()

    sma = close.rolling(n_ma, min_periods=n_ma).mean()

    drop_threshold = -k_sig * vol * np.sqrt(n_drop)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["cum_ret_ndrop"] = cum_ret
    out["vol_median_largo"] = vol_median
    out["roll_min_ndrop"] = roll_min_ndrop
    out["sma_nma"] = sma
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, n_vol, n_drop, k_sig, n_largo, n_ma):
    close = df["close"]
    ind = indicators(df, n_vol, n_drop, k_sig, n_largo, n_ma)

    cond_drop = ind["cum_ret_ndrop"] < ind["drop_threshold"]
    cond_vol_alta = ind["vol"] > ind["vol_median_largo"]
    cond_suelo = close > ind["roll_min_ndrop"]

    entries = cond_drop & cond_vol_alta & cond_suelo
    entries = entries.fillna(False)

    hold_max = 36
    k_stop = 2.5

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    sma_arr = ind["sma_nma"].to_numpy()
    vol_arr = ind["vol"].to_numpy()

    last_exit_bar = -1

    for i in entry_idx:
        if i <= last_exit_bar:
            continue
        entry_price = close_arr[i]
        entry_vol = vol_arr[i]
        exit_bar = None
        j_end = min(i + hold_max, n - 1)
        for j in range(i + 1, j_end + 1):
            bars_elapsed = j - i
            if not np.isnan(sma_arr[j]) and close_arr[j] > sma_arr[j]:
                exit_bar = j
                break
            if not np.isnan(entry_vol) and entry_vol > 0:
                cum_ret_pos = np.log(close_arr[j] / entry_price)
                stop_threshold = -k_stop * entry_vol * np.sqrt(bars_elapsed)
                if cum_ret_pos < stop_threshold:
                    exit_bar = j
                    break
        if exit_bar is None:
            exit_bar = j_end
        exits.iloc[exit_bar] = True
        last_exit_bar = exit_bar

    return entries, exits