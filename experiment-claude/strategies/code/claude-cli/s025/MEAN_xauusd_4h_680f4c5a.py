import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "pct_entrada": (0.05, 0.35, "float"),
    "k_vol": (0.3, 1.2, "float"),
    "pct_salida": (0.4, 0.8, "float"),
    "max_barras": (3, 30, "int"),
}


def indicators(df, n_rango, pct_entrada, k_vol, pct_salida, max_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_low = low.rolling(n_rango).min()
    roll_high = high.rolling(n_rango).max()
    rango = roll_high - roll_low

    pos = (close - roll_low) / rango.replace(0, np.nan)
    vol_media = volume.rolling(n_rango).mean()

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["vol_media"] = vol_media
    out["vol_ratio"] = volume / vol_media.replace(0, np.nan)
    return out


def generate_signals(df, n_rango, pct_entrada, k_vol, pct_salida, max_barras):
    ind = indicators(df, n_rango, pct_entrada, k_vol, pct_salida, max_barras)

    close = df["close"]
    volume = df["volume"]

    # Todo lo usado en t se calcula con barras cerradas hasta t-1
    pos_prev = ind["pos"].shift(1)
    vol_prev = volume.shift(1)
    vol_media_prev = ind["vol_media"].shift(1)
    close_1 = close.shift(1)
    close_2 = close.shift(2)

    entry_cond = (
        (pos_prev < pct_entrada)
        & (vol_prev < k_vol * vol_media_prev)
        & (close_1 > close_2)
    ).fillna(False)

    exit_pos_cond = (pos_prev > pct_salida).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_trade = 0

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_pos_cond.to_numpy()
    entries_arr = entries.to_numpy().copy()
    exits_arr = exits.to_numpy().copy()

    for i in range(n):
        if en_posicion:
            barras_en_trade += 1
            if exit_arr[i] or barras_en_trade >= max_barras:
                exits_arr[i] = True
                en_posicion = False
                barras_en_trade = 0
        else:
            if entry_arr[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits