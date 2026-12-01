import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "mult_vol": (1.2, 3.0, "float"),
    "range_pos": (0.1, 0.4, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, k_sigma, mult_vol, range_pos, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n).std()
    vol_mean = volume.rolling(vol_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    sma = close.rolling(vol_n).mean()

    capitulation_price = ret < (-k_sigma * ret_std)
    capitulation_volume = volume > (mult_vol * vol_mean)
    capitulation_close_low = close_pos_in_range < range_pos

    capitulation_bar = (
        capitulation_price.fillna(False)
        & capitulation_volume.fillna(False)
        & capitulation_close_low.fillna(False)
    )

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["vol_mean"] = vol_mean
    out["close_pos_in_range"] = close_pos_in_range
    out["sma"] = sma
    out["capitulation_bar"] = capitulation_bar
    return out


def generate_signals(df, vol_n, k_sigma, mult_vol, range_pos, hold_max):
    ind = indicators(df, vol_n, k_sigma, mult_vol, range_pos, hold_max)

    close = df["close"]
    sma = ind["sma"]

    # Entrada en la barra siguiente a la barra de capitulación (evita look-ahead).
    entries = ind["capitulation_bar"].shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_val = sma_arr[i]
            normalized = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            timed_out = bars_in_trade >= hold_max
            if normalized or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            # No se permiten nuevas entradas mientras hay posición abierta.
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    # entries ya no debe disparar mientras hay posición abierta; se recalcula
    # respetando que solo se entra si no había posición previa abierta.
    entries_final = np.zeros(n, dtype=bool)
    in_position = False
    bars_in_trade = 0
    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_val = sma_arr[i]
            normalized = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            timed_out = bars_in_trade >= hold_max
            if normalized or timed_out:
                in_position = False
                bars_in_trade = 0
            continue
        if entries_arr[i]:
            entries_final[i] = True
            in_position = True
            bars_in_trade = 0

    entries = pd.Series(entries_final, index=df.index)

    return entries, exits