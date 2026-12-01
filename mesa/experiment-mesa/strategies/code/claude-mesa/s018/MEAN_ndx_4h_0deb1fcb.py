import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "w_dn": (6, 16, "int"),
    "k_conc": (0.55, 1.0, "float"),
    "theta": (0.15, 0.6, "float"),
}


def indicators(df, w_dn, k_conc, theta):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    sigma_bar = log_ret.rolling(60).std()

    high = df["high"]
    low = df["low"]
    tr = high - low
    atr20 = tr.rolling(20).mean().shift(1)

    S = -(np.log(close / close.shift(w_dn)))

    worst_ret = log_ret.rolling(w_dn).min()
    D = -worst_ret

    threshold = 1.2 * sigma_bar * math.sqrt(w_dn)

    ratio = D / S.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma_bar"] = sigma_bar
    out["atr20"] = atr20
    out["S"] = S
    out["D"] = D
    out["threshold"] = threshold
    out["ratio"] = ratio
    return out


def generate_signals(df, w_dn, k_conc, theta):
    ind = indicators(df, w_dn, k_conc, theta)
    close = df["close"]
    idx = df.index

    S = ind["S"]
    D = ind["D"]
    threshold = ind["threshold"]
    ratio = ind["ratio"]
    atr20 = ind["atr20"]

    cond_material = S >= threshold
    cond_conc = ratio >= k_conc
    is_midnight = idx.hour == 0

    raw_entry = cond_material & cond_conc & (~is_midnight)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr20.values
    D_vals = D.values
    raw_entry_vals = raw_entry.values
    is_midnight_vals = is_midnight

    max_hold = 2 * w_dn

    position_open = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_D = np.nan
    entry_idx = -1

    for i in range(n):
        if position_open:
            bars_held = i - entry_idx
            target_price = entry_price * math.exp(theta * entry_D)
            stop_price = entry_price - 2.0 * entry_atr

            cur_close = close_vals[i]

            cond_a = cur_close >= target_price
            cond_b = cur_close <= stop_price
            cond_c = bars_held >= max_hold

            should_exit = cond_a or cond_b or cond_c

            if should_exit:
                if is_midnight_vals[i] and i < n - 1:
                    # defer exit to next bar's close
                    pass
                else:
                    exits[i] = True
                    position_open = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    entry_D = np.nan
                    entry_idx = -1
        else:
            if raw_entry_vals[i] and not np.isnan(atr_vals[i]) and not np.isnan(D_vals[i]):
                entries[i] = True
                position_open = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_D = D_vals[i]
                entry_idx = i

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s