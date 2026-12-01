import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (1, 10, "int"),
    "pct_of_range": (0.1, 0.5, "float"),
    "vol_mult": (0.8, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
    "vol_window": (10, 80, "int"),
}


def indicators(df, entry_hour, pct_of_range, vol_mult, hold_bars, vol_window):
    hour = df.index.hour
    date = df.index.date
    date_s = pd.Series(date, index=df.index)

    # Rango del día en curso, calculado solo con barras ya cerradas (incluye la actual)
    grp = date_s.groupby(date_s)
    day_high = df["high"].groupby(date_s).cummax()
    day_low = df["low"].groupby(date_s).cummin()
    day_range = (day_high - day_low).replace(0, np.nan)

    pos_in_range = (df["close"] - day_low) / day_range

    vol_mean = df["volume"].rolling(vol_window, min_periods=vol_window).mean()
    vol_ratio = df["volume"] / vol_mean.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["day_range"] = day_range
    out["pos_in_range"] = pos_in_range
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, entry_hour, pct_of_range, vol_mult, hold_bars, vol_window):
    ind = indicators(df, entry_hour, pct_of_range, vol_mult, hold_bars, vol_window)

    hour = ind["hour"]
    date_s = pd.Series(df.index.date, index=df.index)

    is_entry_hour = hour == entry_hour
    near_low = ind["pos_in_range"] <= pct_of_range
    high_vol = ind["vol_ratio"] >= vol_mult

    valid = ind["day_range"].notna() & ind["vol_mean"].notna()

    entries = is_entry_hour & near_low & high_vol & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # Marca el último bar de cada sesión (día) como cierre forzado de la sesión siguiente
    is_last_bar_of_day = date_s != date_s.shift(-1)
    is_last_bar_of_day.iloc[-1] = True

    entry_idx = np.where(entries.values)[0]
    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        # Buscar el cierre forzado: el fin de la sesión siguiente a la de entrada
        entry_date = date_s.iloc[i]
        # encontrar el último índice cuyo date sea el día siguiente de sesión (siguiente fecha distinta)
        future_dates = date_s.iloc[i + 1:]
        later_days = future_dates[future_dates != entry_date]
        if len(later_days) > 0:
            next_session_date = later_days.iloc[0]
            # último bar de esa sesión siguiente
            mask_next_session = (date_s == next_session_date)
            last_idx_next_session = np.where(mask_next_session.values)[0]
            forced_close_i = last_idx_next_session[-1] if len(last_idx_next_session) > 0 else n - 1
        else:
            forced_close_i = n - 1

        final_exit_i = min(exit_i, forced_close_i)
        exits.iloc[final_exit_i] = True

    return entries, exits