import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_bars": (3, 15, "int"),
    "vol_window": (20, 80, "int"),
    "k_ret": (0.5, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, ret_bars, vol_window, k_ret, hold_bars):
    close = df["close"]
    volume = df["volume"]

    is_weekend = pd.Series(df.index.dayofweek, index=df.index).isin([5, 6])

    log_ret = np.log(close / close.shift(1))
    cum_ret = close.pct_change(ret_bars)

    rolling_ret_std = log_ret.rolling(ret_bars).sum().rolling(vol_window).std()

    vol_median = volume.rolling(vol_window).median()

    out = pd.DataFrame(index=df.index)
    out["is_weekend"] = is_weekend
    out["cum_ret"] = cum_ret
    out["rolling_ret_std"] = rolling_ret_std
    out["vol_median"] = vol_median
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, ret_bars, vol_window, k_ret, hold_bars):
    ind = indicators(df, ret_bars, vol_window, k_ret, hold_bars)

    close = df["close"]
    is_weekend = ind["is_weekend"]
    cum_ret = ind["cum_ret"]
    ret_std = ind["rolling_ret_std"]
    vol_median = ind["vol_median"]
    volume = ind["volume"]

    # Todas las condiciones se evalúan con la barra ya cerrada (shift(1)),
    # de modo que la entrada se decide con información disponible al cierre
    # de la barra anterior, nunca con la barra en curso.
    is_weekend_closed = is_weekend.shift(1).fillna(False).astype(bool)
    cum_ret_closed = cum_ret.shift(1)
    ret_std_closed = ret_std.shift(1)
    volume_closed = volume.shift(1)
    vol_median_closed = vol_median.shift(1)

    thin_book = is_weekend_closed
    weak_drop = cum_ret_closed < (-k_ret * ret_std_closed)
    low_volume = volume_closed < vol_median_closed

    entries = (thin_book & weak_drop & low_volume).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    ret_std_vals = ret_std_closed.to_numpy()
    dow = pd.Series(df.index.dayofweek, index=df.index).to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        ref_std = ret_std_vals[i]
        if np.isnan(ref_std):
            continue
        # precio de cierre previo al tramo de debilidad (al momento de entrar)
        pre_weak_close = close_vals[i - 1] if i - 1 >= 0 else entry_price

        exit_j = None
        for j in range(i + 1, min(i + 1 + hold_bars, n)):
            ret_since_entry = (close_vals[j] / entry_price) - 1.0
            cond_b = ret_since_entry > (k_ret * ref_std)
            cond_c = (dow[j] <= 4) and (close_vals[j] >= pre_weak_close)
            if cond_b or cond_c:
                exit_j = j
                break
        if exit_j is None:
            exit_j = min(i + hold_bars, n - 1)

        exits.iloc[exit_j] = True

    return entries, exits