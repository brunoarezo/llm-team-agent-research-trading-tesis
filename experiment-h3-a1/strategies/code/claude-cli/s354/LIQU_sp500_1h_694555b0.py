import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 15, "int"),
    "vol_win": (20, 120, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "trend_n": (50, 250, "int"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_barras, vol_win, k_sigma, trend_n, hold_max):
    close = df["close"]
    ret1 = close.pct_change()

    ret_acum = close.pct_change(n_barras)

    vol_n = ret1.rolling(n_barras).std()
    vol_ref = vol_n.rolling(vol_win).mean()

    z = ret_acum / (vol_ref * np.sqrt(n_barras))

    ma_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["vol_ref"] = vol_ref
    out["z_score"] = z
    out["ma_trend"] = ma_trend
    out["hold_max"] = hold_max
    return out


def generate_signals(df, n_barras, vol_win, k_sigma, trend_n, hold_max):
    close = df["close"]
    ret1 = close.pct_change()

    ret_acum = close.pct_change(n_barras)
    vol_n = ret1.rolling(n_barras).std()
    vol_ref = vol_n.rolling(vol_win).mean()
    z = ret_acum / (vol_ref * np.sqrt(n_barras))

    ma_trend = close.rolling(trend_n).mean()
    ma_salida = close.rolling(n_barras).mean()

    cond_sobreventa = z < -k_sigma
    cond_tendencia = close > ma_trend

    entries = (cond_sobreventa & cond_tendencia).fillna(False)

    salida_ma = (close > ma_salida).fillna(False)
    salida_tendencia = (close < ma_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries.values
    salida_ma_arr = salida_ma.values
    salida_tendencia_arr = salida_tendencia.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if salida_ma_arr[i] or salida_tendencia_arr[i] or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        if not en_posicion and entries_arr[i] and not exits_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits