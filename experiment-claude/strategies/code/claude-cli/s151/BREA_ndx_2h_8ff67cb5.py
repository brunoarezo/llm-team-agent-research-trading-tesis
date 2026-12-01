import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),      # ventana de ruptura de rango (Donchian de entrada)
    "squeeze_q": (0.3, 0.9, "float"),   # umbral de contraccion de volatilidad (fraccion de la mediana de ATR)
    "vol_mult": (1.0, 3.0, "float"),    # multiplo de volumen (tics) exigido en la barra de ruptura
    "exit_n": (5, 40, "int"),           # ventana de salida trailing (Donchian de salida)
    "atr_mult": (1.0, 4.0, "float"),    # multiplo de ATR para el stop desde el precio de entrada
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, donchian_n, squeeze_q, vol_mult, exit_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    tr = _true_range(df)

    # Rango medio verdadero de 20 barras y su mediana historica de 250 barras,
    # medidos con datos hasta la barra previa a la actual (sin usar la barra en curso).
    atr20 = tr.rolling(20).mean()
    atr_median250 = atr20.rolling(250).median()
    squeeze_ratio = atr20.shift(1) / atr_median250.shift(1)

    # Volumen de tics respecto a su propia media de 20 barras.
    vol_mean20 = volume.rolling(20).mean()
    vol_ratio = volume / vol_mean20

    # Nivel de ruptura: maximo de las ultimas donchian_n barras, excluyendo la actual.
    donchian_high_prev = high.rolling(donchian_n).max().shift(1)

    # Nivel de salida trailing: minimo de las ultimas exit_n barras, excluyendo la actual.
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # ATR de 14 barras para el stop desde el precio de entrada.
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr20": atr20,
            "atr_median250": atr_median250,
            "squeeze_ratio": squeeze_ratio,
            "squeeze_threshold": pd.Series(squeeze_q, index=df.index),
            "vol_mean20": vol_mean20,
            "vol_ratio": vol_ratio,
            "vol_threshold": pd.Series(vol_mult, index=df.index),
            "donchian_high_prev": donchian_high_prev,
            "donchian_low_exit": donchian_low_exit,
            "atr14": atr14,
            "atr_stop_mult": pd.Series(atr_mult, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, squeeze_q, vol_mult, exit_n, atr_mult):
    ind = indicators(df, donchian_n, squeeze_q, vol_mult, exit_n, atr_mult)
    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    squeeze_ok = ind["squeeze_ratio"] < squeeze_q
    vol_ok = ind["vol_ratio"] > vol_mult

    raw_entry = (breakout & squeeze_ok & vol_ok).fillna(False)

    donchian_low_exit = ind["donchian_low_exit"]
    atr14 = ind["atr14"]

    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    donchian_low_vals = donchian_low_exit.to_numpy()
    atr14_vals = atr14.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        c = close_vals[i]

        if in_position:
            trail_hit = (not np.isnan(donchian_low_vals[i])) and (c < donchian_low_vals[i])
            atr_val = atr14_vals[i]
            atr_hit = (not np.isnan(atr_val)) and (c < entry_price - atr_mult * atr_val)
            if trail_hit or atr_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if raw_entry_vals[i] and not np.isnan(c):
                entries[i] = True
                in_position = True
                entry_price = c

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits