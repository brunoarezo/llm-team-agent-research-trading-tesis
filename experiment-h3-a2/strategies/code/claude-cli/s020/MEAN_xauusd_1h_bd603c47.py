import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (13, 21, "int"),
    "k_rango": (1.2, 2.5, "float"),
    "k_pos": (0.15, 0.45, "float"),
    "d_tend": (0.005, 0.04, "float"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, h_ini, k_rango, k_pos, d_tend, hold_bars):
    n_vol = 48
    n_tend = 120
    w = 3

    rango = df["high"] - df["low"]
    atrp = rango.rolling(n_vol, min_periods=n_vol).mean()
    ma_larga = df["close"].rolling(n_tend, min_periods=n_tend).mean()

    hora = pd.Series(df.index, index=df.index).apply(lambda t: t.hour)
    en_ventana = (hora >= h_ini) & (hora < h_ini + w)

    rango_norm = rango / atrp
    pos_cierre = (df["close"] - df["low"]) / rango.replace(0, np.nan)
    dist_tend = df["close"] / ma_larga - 1.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atrp"] = atrp
    out["ma_larga"] = ma_larga
    out["hora"] = hora
    out["en_ventana"] = en_ventana
    out["rango_norm"] = rango_norm
    out["pos_cierre"] = pos_cierre
    out["dist_tend"] = dist_tend
    return out


def generate_signals(df, h_ini, k_rango, k_pos, d_tend, hold_bars):
    ind = indicators(df, h_ini, k_rango, k_pos, d_tend, hold_bars)

    cond_ventana = ind["en_ventana"]
    cond_rango = ind["rango_norm"] > k_rango
    cond_pos = ind["pos_cierre"] < k_pos
    cond_tend = ind["dist_tend"] > -d_tend

    señal = cond_ventana & cond_rango & cond_pos & cond_tend
    señal = señal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atrp_vals = ind["atrp"].values
    señal_vals = señal.values

    en_posicion = False
    idx_entrada = -1
    high_señal = np.nan
    low_señal = np.nan
    atrp_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if señal_vals[i] and not np.isnan(atrp_vals[i]):
                entries.iloc[i] = True
                en_posicion = True
                idx_entrada = i
                high_señal = high[i]
                low_señal = low[i]
                atrp_entrada = atrp_vals[i]
        else:
            salir = False
            if close[i] >= high_señal:
                salir = True
            elif close[i] < low_señal - 1.0 * atrp_entrada:
                salir = True
            elif (i - idx_entrada) >= hold_bars:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                idx_entrada = -1
                high_señal = np.nan
                low_señal = np.nan
                atrp_entrada = np.nan

    return entries, exits