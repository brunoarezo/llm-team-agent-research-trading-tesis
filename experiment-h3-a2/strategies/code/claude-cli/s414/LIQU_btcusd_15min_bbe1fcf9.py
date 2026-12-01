import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent_sigma": (24, 240, "int"),
    "k_sigma": (1.5, 4.0, "float"),
    "recup_frac": (0.2, 0.9, "float"),
    "hold_bars": (2, 32, "int"),
}


def indicators(df, vent_sigma, k_sigma, recup_frac, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    # Desviación estándar de retornos usando solo barras cerradas previas
    # (shift(1) para no incluir la barra actual en su propia estadística)
    rolling_std = ret.shift(1).rolling(window=vent_sigma, min_periods=vent_sigma).std()

    # z-score del retorno actual respecto a la volatilidad reciente
    zscore = ret / rolling_std

    # Posición del cierre dentro del rango de la propia barra (0=mínimo, 1=máximo)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (close - df["low"]) / bar_range

    # Día de la semana (0=lunes ... 5=sábado, 6=domingo) usando el índice temporal
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_weekend = dow.isin([5, 6])

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["rolling_std"] = rolling_std
    out["zscore"] = zscore
    out["close_pos_in_range"] = close_pos_in_range
    out["is_weekend"] = is_weekend
    out["bar_low"] = df["low"]
    out["bar_range"] = bar_range
    return out


def generate_signals(df, vent_sigma, k_sigma, recup_frac, hold_bars):
    ind = indicators(df, vent_sigma, k_sigma, recup_frac, hold_bars)

    close = df["close"]
    n = len(df)

    cond_weekend = ind["is_weekend"].fillna(False)
    cond_drop = ind["zscore"] < -k_sigma
    cond_lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)

    raw_entry = (cond_weekend & cond_drop & cond_lower_third).fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    bar_low_arr = ind["bar_low"].to_numpy(dtype=float)
    bar_range_arr = ind["bar_range"].to_numpy(dtype=float)
    close_arr = close.to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_range = np.nan
    target_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(target_price)) and (high_arr[i] >= target_price)
            timed_out = bars_held >= hold_bars

            if recovered or timed_out:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_range = np.nan
                target_price = np.nan
            continue

        if raw_entry[i] and not np.isnan(bar_range_arr[i]) and bar_range_arr[i] > 0:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_low = bar_low_arr[i]
            entry_range = bar_range_arr[i]
            target_price = entry_low + recup_frac * entry_range

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s