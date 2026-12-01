import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "ma_salida": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_barras, k_atr, mult_vol, ma_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_n = max(int(n_barras) * 3, 14)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    caida = (close - close.shift(n_barras)) / close.shift(n_barras)
    umbral_caida = -k_atr * atr / close

    vol_media = volume.rolling(96, min_periods=96).mean().shift(1)
    vol_ratio = volume / vol_media

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    ma_sal = close.rolling(ma_salida, min_periods=ma_salida).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida"] = caida
    out["umbral_caida"] = umbral_caida
    out["vol_ratio"] = vol_ratio
    out["posicion_cierre"] = posicion_cierre
    out["ma_salida"] = ma_sal
    return out


def generate_signals(df, n_barras, k_atr, mult_vol, ma_salida, hold_max):
    ind = indicators(df, n_barras, k_atr, mult_vol, ma_salida, hold_max)
    close = df["close"]

    cond_caida = ind["caida"] < ind["umbral_caida"]
    cond_vol = ind["vol_ratio"] > mult_vol
    cond_tercio_inferior = ind["posicion_cierre"] < (1.0 / 3.0)

    señal = cond_caida & cond_vol & cond_tercio_inferior
    señal = señal.fillna(False)

    entries = señal.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_pos = 0

    close_vals = close.values
    ma_vals = ind["ma_salida"].values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            ma_val = ma_vals[i]
            salida_ma = (not np.isnan(ma_val)) and (close_vals[i] > ma_val)
            salida_hold = barras_en_pos >= hold_max
            if salida_ma or salida_hold:
                exits_vals[i] = True
                en_posicion = False
                barras_en_pos = 0
        if entries_vals[i] and not en_posicion:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits