import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dose": (0.3, 2.5, "float"),
    "hold_bars": (1, 10, "int"),
    "tp_frac": (0.2, 3.0, "float"),
    "sl_frac": (1.0, 6.0, "float"),
}

_VALID_HOURS = (4, 8, 12, 16, 20)
_ENTRY_HOURS = (12, 16)
_EXIT_HOURS = (4, 8, 12, 16)
_SIGMA_WINDOW = 90


def _compute_core(df):
    hour = pd.Series(df.index.hour, index=df.index)
    valid_mask = hour.isin(_VALID_HOURS)

    r = df["close"] / df["open"] - 1.0

    # sigma(t): desviacion tipica de r sobre las ultimas 90 barras de horas
    # 4,8,12,16,20 hasta la barra t inclusive. Se calcula solo sobre el
    # subconjunto de barras validas (sin mirar el futuro: rolling es causal).
    r_valid = r[valid_mask]
    sigma_valid = r_valid.rolling(window=_SIGMA_WINDOW, min_periods=_SIGMA_WINDOW).std()

    sigma = pd.Series(np.nan, index=df.index)
    sigma.loc[sigma_valid.index] = sigma_valid.values

    return hour, valid_mask, r, sigma


def indicators(df, dose, hold_bars, tp_frac, sl_frac):
    hour, valid_mask, r, sigma = _compute_core(df)

    d = -r  # magnitud del descuelgue (positiva cuando r es negativo)
    threshold = dose * sigma
    tp_mult = 1.0 + tp_frac * d
    sl_mult = 1.0 - sl_frac * d

    out = pd.DataFrame(
        {
            "hour": hour,
            "valid_bar": valid_mask.astype(float),
            "r": r,
            "sigma": sigma,
            "d": d,
            "dose_threshold": threshold,
            "tp_target_mult": tp_mult,
            "sl_target_mult": sl_mult,
            "hold_bars_param": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, dose, hold_bars, tp_frac, sl_frac):
    n = len(df)
    hour, valid_mask, r, sigma = _compute_core(df)

    hour_arr = hour.values
    valid_arr = valid_mask.values
    r_arr = r.values
    sigma_arr = sigma.values
    close_arr = df["close"].values

    entry_hour_mask = np.isin(hour_arr, _ENTRY_HOURS)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_positions = np.flatnonzero(valid_arr)

    position_open = False
    entry_rank = -1
    target = np.nan
    stop = np.nan

    for rank, i in enumerate(valid_positions):
        h = hour_arr[i]

        if position_open and h != 20:
            c = close_arr[i]
            hit_sl = c <= stop
            hit_tp = c >= target
            bars_since_entry = rank - entry_rank
            hold_reached = bars_since_entry >= hold_bars

            if hit_sl:
                exits[i] = True
                position_open = False
            elif hit_tp:
                exits[i] = True
                position_open = False
            elif hold_reached:
                exits[i] = True
                position_open = False

        if (not position_open) and entry_hour_mask[i]:
            s = sigma_arr[i]
            if not np.isnan(s) and r_arr[i] <= -dose * s:
                d = -r_arr[i]
                entries[i] = True
                position_open = True
                entry_rank = rank
                entry_close = close_arr[i]
                target = entry_close * (1.0 + tp_frac * d)
                stop = entry_close * (1.0 - sl_frac * d)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s