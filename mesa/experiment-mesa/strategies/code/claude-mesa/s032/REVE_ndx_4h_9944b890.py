import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (20, 50, "int"),
    "q_lo": (0.15, 0.35, "float"),
    "v_mult": (1.0, 1.8, "float"),
    "hold_max": (3, 6, "int"),
}


def _broker_hour(df):
    return df.index.hour


def indicators(df, N, q_lo, v_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    hour = _broker_hour(df)

    # Cuantil bajo y mediana de la ventana pasada [t-N..t-1]
    q_low_series = close.rolling(window=N).quantile(q_lo).shift(1)
    median_series = close.rolling(window=N).median().shift(1)
    window_min_series = close.rolling(window=N).min().shift(1)

    # Evento de precio: close actual por debajo del cuantil bajo
    below_q = close < q_low_series
    below_q_prev = below_q.shift(1).fillna(False).astype(bool)
    fresh_breach = below_q & (~below_q_prev)

    # Mediana de volumen de las ultimas 20 barras de la MISMA hora del broker
    hour_s = pd.Series(hour, index=df.index)
    vol_hour_median = pd.Series(index=df.index, dtype=float)
    for h in hour_s.unique():
        mask = hour_s == h
        vol_h = volume.where(mask)
        med_h = vol_h.rolling(window=20, min_periods=1).median()
        med_h_shifted = med_h.shift(1)
        vol_hour_median[mask] = med_h_shifted[mask]

    vol_threshold = vol_hour_median * v_mult
    vol_ratify = volume > vol_threshold

    operable = hour_s != 0

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["q_low"] = q_low_series
    out["median_window"] = median_series
    out["window_min"] = window_min_series
    out["below_q"] = below_q
    out["fresh_breach"] = fresh_breach
    out["vol_hour_median"] = vol_hour_median
    out["vol_threshold"] = vol_threshold
    out["vol_ratify"] = vol_ratify
    out["operable"] = operable
    out["hour"] = hour_s
    return out


def generate_signals(df, N, q_lo, v_mult, hold_max):
    close = df["close"]
    n = len(df)
    ind = indicators(df, N, q_lo, v_mult, hold_max)

    fresh_breach = ind["fresh_breach"].fillna(False).to_numpy()
    vol_ratify = ind["vol_ratify"].fillna(False).to_numpy()
    operable = ind["operable"].to_numpy()
    median_window = ind["median_window"].to_numpy()
    window_min_frozen = ind["window_min"].to_numpy()
    close_arr = close.to_numpy()
    hour_arr = ind["hour"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_window_min = np.nan
    last_signal_idx = -10 ** 9  # re-armado

    for t in range(n):
        if in_position:
            bars_since_entry = t - entry_idx
            can_close_here = operable[t]
            if can_close_here:
                cond_timeout = bars_since_entry >= hold_max
                cond_back_to_median = (not np.isnan(median_window[t])) and (close_arr[t] > median_window[t])
                cond_structural_fail = (not np.isnan(entry_window_min)) and (close_arr[t] < entry_window_min)
                if cond_timeout or cond_back_to_median or cond_structural_fail:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    entry_window_min = np.nan
            continue

        # Solo evaluar entrada si no hay posicion abierta
        if not operable[t]:
            continue

        rearm_ok = (t - last_signal_idx) > 3

        if fresh_breach[t] and vol_ratify[t] and rearm_ok:
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_window_min = window_min_frozen[t]
            last_signal_idx = t

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s