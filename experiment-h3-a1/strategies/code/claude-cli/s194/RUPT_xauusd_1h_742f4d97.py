import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "corto_n": (5, 20, "int"),        # ventana ATR corta (compresion de volatilidad)
    "largo_n": (40, 150, "int"),      # ventana ATR larga (referencia de rango "normal")
    "comp_q": (0.3, 0.9, "float"),    # umbral de compresion: ATR_corto/ATR_largo <= comp_q
    "ruptura_n": (5, 40, "int"),      # barras previas para el nivel de ruptura (max high)
    "stop_atr": (0.5, 3.0, "float"),  # distancia del stop en multiplos de ATR_largo
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, corto_n, largo_n, comp_q, ruptura_n, stop_atr):
    close = df["close"]
    high = df["high"]

    tr = _true_range(df)
    atr_corto = tr.rolling(corto_n, min_periods=corto_n).mean()
    atr_largo = tr.rolling(largo_n, min_periods=largo_n).mean()
    atr_ratio = atr_corto / atr_largo

    # nivel de ruptura: maximo de las 'ruptura_n' barras ANTERIORES a la actual
    breakout_level = high.shift(1).rolling(ruptura_n, min_periods=ruptura_n).max()

    # filtro estructural fijo (definido por la propia idea, no es un umbral fino):
    # SMA200 actual vs SMA200 de hace 50 barras
    sma200 = close.rolling(200, min_periods=200).mean()
    sma200_prev50 = sma200.shift(50)
    filter_ok = (sma200 > sma200_prev50).astype(float)

    compression_ratio_prev = atr_ratio.shift(1)
    is_compressed_prev = (compression_ratio_prev <= comp_q).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_corto": atr_corto,
            "atr_largo": atr_largo,
            "atr_ratio": atr_ratio,
            "breakout_level": breakout_level,
            "sma200": sma200,
            "sma200_prev50": sma200_prev50,
            "filter_ok": filter_ok,
            "compression_ratio_prev": compression_ratio_prev,
            "is_compressed_prev": is_compressed_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, corto_n, largo_n, comp_q, ruptura_n, stop_atr):
    ind = indicators(df, corto_n, largo_n, comp_q, ruptura_n, stop_atr)

    close = df["close"].values
    breakout_level = ind["breakout_level"].values
    atr_largo = ind["atr_largo"].values
    is_compressed_prev = ind["is_compressed_prev"].values
    filter_ok = ind["filter_ok"].values

    # senal cruda de expansion tras compresion, con filtro estructural
    raw_entry = (
        (close > breakout_level)
        & (is_compressed_prev > 0.5)
        & (filter_ok > 0.5)
        & ~np.isnan(breakout_level)
        & ~np.isnan(atr_largo)
    )

    # parametros de salida no ligados a escala de capital (fijos, exigidos por la tesis):
    # objetivo en multiplos de ATR_largo (hueco de liquidez recorrido) y horizonte maximo
    objetivo_atr = 3.0
    hold_max = 80

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                entry_bar = i
                stop_level = breakout_level[i] - stop_atr * atr_largo[i]
                target_level = close[i] + objetivo_atr * atr_largo[i]
        else:
            bars_held = i - entry_bar
            if (
                close[i] < stop_level
                or close[i] > target_level
                or bars_held >= hold_max
            ):
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits