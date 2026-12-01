import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 40, "int"),
    "g": (0.5, 3.0, "float"),
}


def indicators(df, k, g):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Bloque viejo rezagado: barras t-2k..t-k-1 (no solapa la ventana de la senal)
    sig_old = log_ret.shift(k).rolling(window=k, min_periods=k).std(ddof=0)

    ret_rec = close / close.shift(k) - 1.0
    ret_old = close.shift(k) / close.shift(2 * k) - 1.0

    threshold = g * sig_old * np.sqrt(k)

    out = pd.DataFrame(index=df.index)
    out["ret_rec"] = ret_rec
    out["ret_old"] = ret_old
    out["sig_old"] = sig_old
    out["threshold"] = threshold
    return out


def generate_signals(df, k, g):
    close = df["close"]
    ind = indicators(df, k, g)

    ret_rec = ind["ret_rec"]
    ret_old = ind["ret_old"]
    threshold = ind["threshold"]

    hour = pd.Series(df.index, index=df.index).apply(
        lambda ts: ts.hour if hasattr(ts, "hour") else np.nan
    )
    not_midnight = hour != 0

    cond_break = ret_rec >= threshold
    cond_old_not_up = ret_old <= 0

    entry_signal = cond_break & cond_old_not_up & not_midnight
    entry_signal = entry_signal.fillna(False)

    hold_limit = int(min(round(0.75 * k), 24))
    hold_limit = max(hold_limit, 1)
    trail_window = max(int(round(k / 2)), 1)

    roll_min_close = close.rolling(window=trail_window, min_periods=trail_window).min()
    # Rastro: close actual vs minimo de las trail_window barras ANTERIORES (sin incluir la actual)
    trail_min_prev = roll_min_close.shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    trail_min_arr = trail_min_prev.to_numpy()
    not_midnight_arr = not_midnight.to_numpy()

    in_position = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if pending_exit:
            if not_midnight_arr[i]:
                exits[i] = True
                in_position = False
                entry_idx = -1
                pending_exit = False
            # si es medianoche, se espera a la siguiente barra
            continue

        if in_position:
            bars_held = i - entry_idx
            cond_time = bars_held >= hold_limit
            cond_trail = (
                not np.isnan(trail_min_arr[i]) and close_arr[i] < trail_min_arr[i]
            )
            should_exit = cond_time or cond_trail

            if should_exit:
                if not_midnight_arr[i]:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                else:
                    pending_exit = True
            continue

        if entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits