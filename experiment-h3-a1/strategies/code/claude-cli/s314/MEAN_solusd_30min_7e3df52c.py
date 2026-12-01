import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 12, "int"),
    "k_sigma": (0.8, 3.0, "float"),
    "mult_vol": (0.4, 1.2, "float"),
    "vent": (20, 80, "int"),
    "vent_ma": (10, 60, "int"),
}


def indicators(df, n_caida, k_sigma, mult_vol, vent, vent_ma):
    close = df["close"]
    ret1 = close.pct_change()

    ret_acum = close.pct_change(n_caida)

    ret_acum_hist = close.pct_change(n_caida)
    sigma_ret = ret_acum_hist.rolling(vent).std()

    vol = df["volume"]
    vol_media = vol.rolling(vent).mean()

    ma_precio = close.rolling(vent_ma).mean()

    prev_low = df["low"].shift(1)

    high_low = df["high"] - df["low"]
    high_close_prev = (df["high"] - close.shift(1)).abs()
    low_close_prev = (df["low"] - close.shift(1)).abs()
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    atr = tr.rolling(n_caida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["ret_acum"] = ret_acum
    out["sigma_ret"] = sigma_ret
    out["umbral_caida"] = -k_sigma * sigma_ret
    out["vol"] = vol
    out["vol_media"] = vol_media
    out["umbral_vol"] = mult_vol * vol_media
    out["ma_precio"] = ma_precio
    out["prev_low"] = prev_low
    out["atr"] = atr
    return out


def generate_signals(df, n_caida, k_sigma, mult_vol, vent, vent_ma):
    ind = indicators(df, n_caida, k_sigma, mult_vol, vent, vent_ma)
    close = df["close"]

    cond_caida = ind["ret_acum"] < ind["umbral_caida"]
    cond_vol_bajo = ind["vol"] < ind["umbral_vol"]
    cond_no_nuevo_minimo = close > ind["prev_low"]

    entries = cond_caida & cond_vol_bajo & cond_no_nuevo_minimo
    entries = entries.fillna(False)

    cond_recupera_ma = close > ind["ma_precio"]

    hold_max = vent_ma
    k_stop = 2.0

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    stop_nivel = np.nan
    barras_en_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ind["ma_precio"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_pos += 1
            salir = False
            if not np.isnan(ma_arr[i]) and close_arr[i] > ma_arr[i]:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if not np.isnan(stop_nivel) and close_arr[i] < stop_nivel:
                salir = True
            if salir:
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_nivel = np.nan
                barras_en_pos = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                precio_entrada = close_arr[i]
                atr_val = atr_arr[i]
                if np.isnan(atr_val):
                    atr_val = 0.0
                stop_nivel = precio_entrada - k_stop * atr_val
                barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits