import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "r_tics": (0.3, 1.2, "float"),
    "stop_sigma": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ma, k_sigma, r_tics, stop_sigma, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    std = close.rolling(n_ma, min_periods=n_ma).std()
    vol_ma = volume.rolling(n_ma, min_periods=n_ma).mean()

    lower_band = ma - k_sigma * std
    tick_ratio = volume / vol_ma

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "vol_ma": vol_ma,
            "lower_band": lower_band,
            "tick_ratio": tick_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_sigma, r_tics, stop_sigma, hold_max):
    ind = indicators(df, n_ma, k_sigma, r_tics, stop_sigma, hold_max)
    close = df["close"]
    n = len(df)

    close_vals = close.values
    ma_vals = ind["ma"].values
    std_vals = ind["std"].values
    lower_band_vals = ind["lower_band"].values
    tick_ratio_vals = ind["tick_ratio"].values

    raw_entry_vals = (close_vals < lower_band_vals) & (tick_ratio_vals < r_tics)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_std = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            valid = (
                not np.isnan(ma_vals[i])
                and not np.isnan(std_vals[i])
                and not np.isnan(tick_ratio_vals[i])
            )
            if valid and raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_std = std_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            # La dislocacion se ha absorbido: el cierre vuelve a superar la media.
            if not np.isnan(ma_vals[i]) and close_vals[i] > ma_vals[i]:
                exit_now = True

            # El flujo forzado continua mas alla de lo esperado: se corta.
            if not np.isnan(entry_std) and close_vals[i] < entry_price - stop_sigma * entry_std:
                exit_now = True

            # Tiempo maximo en la dislocacion.
            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_std = np.nan
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits