import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_caida": (0.5, 2.5, "float"),
    "k_vol": (1.2, 3.0, "float"),
    "k_objetivo": (0.5, 3.0, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, n_atr, k_caida, k_vol, k_objetivo, hold_max):
    rango_barra = df["high"] - df["low"]
    atr = rango_barra.rolling(window=n_atr, min_periods=n_atr).mean()

    vol_media = df["volume"].rolling(window=n_atr, min_periods=n_atr).mean()

    cuerpo_bajista = df["open"] - df["close"]

    low_min_prev = df["low"].shift(1).rolling(window=n_atr, min_periods=n_atr).min()
    zona_baja_umbral = low_min_prev + 0.25 * atr

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["atr"] = atr
    out["vol_media"] = vol_media
    out["cuerpo_bajista"] = cuerpo_bajista
    out["low_min_prev"] = low_min_prev
    out["zona_baja_umbral"] = zona_baja_umbral
    return out


def generate_signals(df, n_atr, k_caida, k_vol, k_objetivo, hold_max):
    ind = indicators(df, n_atr, k_caida, k_vol, k_objetivo, hold_max)

    cond_a = (df["close"] < df["open"]) & (ind["cuerpo_bajista"] > k_caida * ind["atr"])
    cond_b = df["volume"] > k_vol * ind["vol_media"]
    cond_c = df["close"] <= ind["zona_baja_umbral"]

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            objetivo_sup = entry_price + k_objetivo * entry_atr
            objetivo_inf = entry_price - k_objetivo * entry_atr

            hit_target = close[i] > objetivo_sup
            hit_stop = close[i] < objetivo_inf
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            if not np.isnan(atr_vals[i]):
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits