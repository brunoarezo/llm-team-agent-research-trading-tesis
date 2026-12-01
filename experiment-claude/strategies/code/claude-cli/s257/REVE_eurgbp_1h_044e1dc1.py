import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.2, 1.5, "float"),
    "n_imp": (2, 8, "int"),
    "k_atr": (1.0, 4.0, "float"),
}


def indicators(df, ma_n, z_entry, z_exit, n_imp, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()
    z = (close - ma) / sd

    ret_imp = close.pct_change(n_imp)

    rango = (high - low)
    atr = rango.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["ret_imp"] = ret_imp
    out["atr"] = atr
    out["umbral_impulso"] = -k_atr * atr
    out["agotamiento"] = ((close > df["open"]) & (low > low.shift(1))).astype(float)
    return out


def generate_signals(df, ma_n, z_entry, z_exit, n_imp, k_atr):
    ind = indicators(df, ma_n=ma_n, z_entry=z_entry, z_exit=z_exit, n_imp=n_imp, k_atr=k_atr)

    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    z = ind["z"]
    ret_imp = ind["ret_imp"]
    umbral_impulso = ind["umbral_impulso"]

    cond_z = z <= -z_entry
    cond_impulso = ret_imp <= umbral_impulso
    cond_agotamiento = (close > open_) & (low > low.shift(1))

    entries = (cond_z & cond_impulso & cond_agotamiento).fillna(False)

    z_exit_cond = (z >= -z_exit).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    z_exit_arr = z_exit_cond.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    hold_max = ma_n  # ligado a la ventana de la media: reutiliza ma_n sin nuevo parámetro libre

    in_pos = False
    bars_in_pos = 0
    entry_low = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            stop_hit = close_arr[i] < entry_low
            time_hit = bars_in_pos >= hold_max
            revert_hit = z_exit_arr[i]
            if stop_hit or time_hit or revert_hit:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                entry_low = np.nan
        else:
            if entries_arr[i]:
                in_pos = True
                bars_in_pos = 0
                entry_low = low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits