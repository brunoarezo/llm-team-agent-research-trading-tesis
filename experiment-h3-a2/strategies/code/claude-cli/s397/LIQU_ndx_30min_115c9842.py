import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 100, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "take_sigma": (0.5, 3.0, "float"),
}


def _session_first_bar_mask(df):
    # Identifica la primera barra de cada sesión (día) presente en el índice.
    dates = df.index.normalize()
    is_new_day = dates != pd.Series(dates, index=df.index).shift(1)
    is_new_day.iloc[0] = True
    return is_new_day


def indicators(df, n_vol, k_sigma, hold_bars, take_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    # Volatilidad de rentabilidades de 30min, calculada SOLO con información
    # hasta el cierre de la barra anterior (shift(1) evita usar la barra actual).
    sigma = ret.rolling(window=n_vol, min_periods=n_vol).std().shift(1)

    is_first_bar = _session_first_bar_mask(df)

    # Rentabilidad de la "primera barra de la sesión" (ya cerrada).
    r_first = ret.where(is_first_bar)

    # Posición del cierre dentro del rango de la barra.
    bar_range = (high - low).replace(0, np.nan)
    close_to_low = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["is_first_bar"] = is_first_bar.astype(float)
    out["r_first"] = r_first
    out["close_to_low_frac"] = close_to_low
    out["threshold"] = -k_sigma * sigma
    out["condition_drop"] = (r_first < out["threshold"]).astype(float)
    out["condition_lower_third"] = (close_to_low < 0.33).astype(float)
    return out


def generate_signals(df, n_vol, k_sigma, hold_bars, take_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(window=n_vol, min_periods=n_vol).std().shift(1)

    is_first_bar = _session_first_bar_mask(df)

    bar_range = (high - low).replace(0, np.nan)
    close_to_low_frac = (close - low) / bar_range

    cond_drop = ret < (-k_sigma * sigma)
    cond_lower_third = close_to_low_frac < 0.33

    entries = is_first_bar & cond_drop & cond_lower_third
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    dates = df.index.normalize()
    entry_idx_list = np.flatnonzero(entries.to_numpy())

    close_arr = close.to_numpy()
    sigma_arr = sigma.to_numpy()

    for i in entry_idx_list:
        entry_price = close_arr[i]
        entry_sigma = sigma_arr[i]
        entry_day = dates[i]
        exit_idx = None

        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            # No cruzar a la sesión siguiente.
            if dates[j] != entry_day:
                exit_idx = j - 1 if j - 1 > i else j
                break
            cum_ret = (close_arr[j] - entry_price) / entry_price
            if not np.isnan(entry_sigma) and cum_ret >= take_sigma * entry_sigma:
                exit_idx = j
                break
            if j == max_j:
                exit_idx = j

        if exit_idx is None:
            exit_idx = max_j

        if exit_idx > i:
            exits.iloc[exit_idx] = True
        elif exit_idx == i and i < n - 1:
            exits.iloc[i + 1] = True

    return entries, exits