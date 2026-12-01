import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_canal": (20, 80, "int"),
    "n_comp": (10, 40, "int"),
    "umbral_comp": (0.4, 1.0, "float"),
    "mult_vol": (1.0, 2.5, "float"),
    "n_salida": (8, 30, "int"),
}


def indicators(df, n_canal, n_comp, umbral_comp, mult_vol, n_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low)

    # Canal Donchian superior/inferior calculado hasta la barra anterior (sin look-ahead)
    donchian_sup = high.rolling(n_canal, min_periods=n_canal).max().shift(1)
    donchian_inf_salida = low.rolling(n_salida, min_periods=n_salida).min().shift(1)

    # Compresión de rango: rango medio reciente vs rango medio de referencia (120 barras fijas)
    n_ref = 120
    rango_medio_reciente = rango.rolling(n_comp, min_periods=n_comp).mean().shift(1)
    rango_medio_ref = rango.rolling(n_ref, min_periods=n_ref).mean().shift(1)
    ratio_compresion = rango_medio_reciente / rango_medio_ref

    # Confirmación de volumen de tics: volumen actual vs media reciente
    vol_medio_reciente = volume.rolling(n_comp, min_periods=n_comp).mean().shift(1)
    ratio_volumen = volume / vol_medio_reciente

    # ATR de 20 barras para la salida por stop (ATR calculado hasta t-1)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["donchian_sup"] = donchian_sup
    out["donchian_inf_salida"] = donchian_inf_salida
    out["ratio_compresion"] = ratio_compresion
    out["ratio_volumen"] = ratio_volumen
    out["atr20"] = atr20
    out["umbral_comp"] = umbral_comp
    out["mult_vol"] = mult_vol
    return out


def generate_signals(df, n_canal, n_comp, umbral_comp, mult_vol, n_salida):
    close = df["close"]
    ind = indicators(df, n_canal, n_comp, umbral_comp, mult_vol, n_salida)

    cond_breakout = close > ind["donchian_sup"]
    cond_compresion = ind["ratio_compresion"] <= umbral_comp
    cond_volumen = ind["ratio_volumen"] >= mult_vol

    entries = (cond_breakout & cond_compresion & cond_volumen).fillna(False)

    hold_max = 60
    mult_atr_salida = 1.5

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    donchian_inf_vals = ind["donchian_inf_salida"].values
    atr_vals = ind["atr20"].values
    entries_vals = entries.values

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_pos:
            if entries_vals[i]:
                in_pos = True
                entry_idx = i
                entry_price = close_vals[i]
                atr_en = atr_vals[i]
                stop_price = entry_price - mult_atr_salida * atr_en if not math.isnan(atr_en) else -np.inf
        else:
            cond_a = (not math.isnan(donchian_inf_vals[i])) and (close_vals[i] < donchian_inf_vals[i])
            cond_b = close_vals[i] < stop_price
            cond_c = (i - entry_idx) >= hold_max
            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan

    return entries, exits