import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (8, 30, "int"),
    "give": (0.4, 0.8, "float"),
    "sl_frac": (0.5, 1.2, "float"),
    "hold_max": (24, 40, "int"),
}


def indicators(df, n_mom, give, sl_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    mom = close - close.shift(n_mom)

    roll_high = high.rolling(window=n_mom, min_periods=n_mom).max()
    roll_low = low.rolling(window=n_mom, min_periods=n_mom).min()
    rango0 = roll_high - roll_low

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["rango0"] = rango0
    return out


def generate_signals(df, n_mom, give, sl_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)
    idx = df.index

    ind = indicators(df, n_mom, give, sl_frac, hold_max)
    mom = ind["mom"].values
    rango0_arr = ind["rango0"].values

    is_midnight = (idx.hour == 0)

    close_v = close.values
    high_v = high.values
    low_v = low.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    p0 = np.nan
    rango0 = np.nan
    pico = np.nan
    entry_bar = -1
    pending_signal_bar = -1

    for t in range(n):
        if not in_position:
            # check if there's a pending signal from a previous bar to execute entry now
            if pending_signal_bar != -1 and t > pending_signal_bar:
                if not is_midnight[t]:
                    # execute entry at open of bar t
                    entries[t] = True
                    in_position = True
                    p0 = close_v[pending_signal_bar] if False else None
                    # p0 should be entry execution price = open[t]; use open column
                    p0 = df["open"].values[t]
                    rango0 = rango0_arr[pending_signal_bar]
                    pico = p0
                    entry_bar = t
                    pending_signal_bar = -1
                else:
                    # still midnight, defer further (shouldn't normally happen twice)
                    pass

            if not in_position and pending_signal_bar == -1:
                # generate signal on bar t if valid momentum
                if not np.isnan(mom[t]) and not np.isnan(rango0_arr[t]) and mom[t] > 0:
                    pending_signal_bar = t
        else:
            # update pico using this closed bar's high (bar t is closed now, after entry_bar)
            if t > entry_bar:
                pico = max(pico, high_v[t])

                bars_held = t - entry_bar

                stop_level = p0 - sl_frac * rango0
                give_level = pico - give * (pico - p0) if pico > p0 else None

                stop_hit = low_v[t] <= stop_level
                give_hit = (give_level is not None) and (close_v[t] <= give_level)

                if stop_hit:
                    # execute at stop level on this bar if not midnight, else defer to next non-midnight open
                    if not is_midnight[t]:
                        exits[t] = True
                        in_position = False
                        entry_bar = -1
                    else:
                        # shift to next bar's open (non-midnight bar)
                        exec_t = t + 1
                        while exec_t < n and is_midnight[exec_t]:
                            exec_t += 1
                        if exec_t < n:
                            exits[exec_t] = True
                        in_position = False
                        entry_bar = -1
                elif give_hit:
                    # execute at open of next bar; if that's midnight, shift further
                    exec_t = t + 1
                    while exec_t < n and is_midnight[exec_t]:
                        exec_t += 1
                    if exec_t < n:
                        exits[exec_t] = True
                    in_position = False
                    entry_bar = -1
                elif bars_held >= hold_max:
                    if not is_midnight[t]:
                        exits[t] = True
                        in_position = False
                        entry_bar = -1
                    else:
                        exec_t = t + 1
                        while exec_t < n and is_midnight[exec_t]:
                            exec_t += 1
                        if exec_t < n:
                            exits[exec_t] = True
                        in_position = False
                        entry_bar = -1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s