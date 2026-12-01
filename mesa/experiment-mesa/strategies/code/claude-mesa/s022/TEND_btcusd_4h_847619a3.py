import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (4, 12, "int"),
    "g": (0.8, 2.0, "float"),
}

_REF_WINDOW = 30
_GIVE_BACK = 0.5


def indicators(df, k, g):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # sig_ref: desviacion tipica de los retornos de 1 barra sobre una ventana
    # FIJA de 30 retornos, rezagada k barras (no se solapa con la senal actual)
    sig_ref = log_ret.shift(k).rolling(window=_REF_WINDOW, min_periods=_REF_WINDOW).std()

    ret_rec = close / close.shift(k) - 1.0
    ret_old = close.shift(k) / close.shift(2 * k) - 1.0

    thresh = sig_ref * math.sqrt(k)

    hold_cap = min(max(round(0.75 * k), 6), 24)
    trail_win = max(round(k / 2), 3)

    trail_floor = close.rolling(window=trail_win, min_periods=trail_win).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sig_ref"] = sig_ref
    out["ret_rec"] = ret_rec
    out["ret_old"] = ret_old
    out["thresh"] = thresh
    out["entry_gate_up"] = ret_rec - g * thresh
    out["entry_gate_down"] = ret_old + _GIVE_BACK * thresh
    out["trail_floor"] = trail_floor
    out["hold_cap"] = hold_cap
    out["trail_win"] = trail_win

    return out


def generate_signals(df, k, g):
    ind = indicators(df, k, g)

    close = df["close"]
    n = len(df)

    broker_hour = df.index.hour

    cond_up = ind["ret_rec"] >= (g * ind["thresh"])
    cond_down = ind["ret_old"] <= (-_GIVE_BACK * ind["thresh"])
    cond_not_midnight = broker_hour != 0

    valid = ind["sig_ref"].notna() & ind["ret_rec"].notna() & ind["ret_old"].notna()

    entry_signal = cond_up & cond_down & cond_not_midnight & valid

    hold_cap = int(ind["hold_cap"].iloc[0]) if n > 0 else 6
    trail_win = ind["trail_win"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    trail_floor_vals = ind["trail_floor"].values
    hour_vals = broker_hour.values
    entry_signal_vals = entry_signal.values

    i = 0
    while i < n:
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            tw = trail_win.iloc[i]
            exit_due_to_clock = bars_held >= hold_cap
            exit_due_to_trail = (
                not np.isnan(trail_floor_vals[i])
                and close_vals[i] < trail_floor_vals[i]
            )
            exit_condition = exit_due_to_clock or exit_due_to_trail

            if exit_condition:
                if hour_vals[i] != 0:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                else:
                    # guarda de medianoche: posponer al cierre de la barra siguiente
                    j = i + 1
                    if j < n:
                        exits.iloc[j] = True
                        in_position = False
                        entry_idx = -1
                        i = j
                    else:
                        in_position = False
                        entry_idx = -1
        i += 1

    return entries, exits