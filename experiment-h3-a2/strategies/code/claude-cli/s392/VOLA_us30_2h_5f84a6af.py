import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_fast": (5, 30, "int"),
    "vol_slow": (60, 280, "int"),
    "ratio_max": (0.5, 0.97, "float"),
    "persist": (2, 12, "int"),
    "trend_len": (80, 300, "int"),
}


def indicators(df, vol_fast, vol_slow, ratio_max, persist, trend_len):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_corta = log_ret.rolling(vol_fast).std()
    vol_larga = log_ret.rolling(vol_slow).std()

    ratio = vol_corta / vol_larga

    sma_trend = close.rolling(trend_len).mean()

    compresion = ratio < ratio_max
    persist_count = compresion.rolling(persist).sum()
    regimen_sostenido = persist_count >= persist

    tendencia_alcista = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["ratio"] = ratio
    out["sma_trend"] = sma_trend
    out["regimen_sostenido"] = regimen_sostenido.astype(float)
    out["tendencia_alcista"] = tendencia_alcista.astype(float)

    return out


def generate_signals(df, vol_fast, vol_slow, ratio_max, persist, trend_len):
    ind = indicators(df, vol_fast, vol_slow, ratio_max, persist, trend_len)

    exit_ratio = ratio_max * 1.4
    hold_bars = persist * 3

    entries = (
        ind["regimen_sostenido"].astype(bool)
        & ind["tendencia_alcista"].astype(bool)
    )
    entries = entries.fillna(False)

    ratio_exp = ind["ratio"] > exit_ratio
    trend_lost = ~ind["tendencia_alcista"].astype(bool)

    exits = (ratio_exp | trend_lost).fillna(False)

    # Aplicar límite de barras en posición (hold_bars) de forma vectorizada:
    # se calcula una salida forzada cuando han pasado hold_bars barras desde
    # una entrada, recorriendo el estado de posición barra a barra sin usar
    # información futura.
    entries_arr = entries.to_numpy()
    exits_arr = exits.to_numpy()
    n = len(entries_arr)
    forced_exit = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exits_arr[i] or bars_in_pos >= hold_bars:
                forced_exit[i] = True
                in_pos = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_pos = True
                bars_in_pos = 0

    exits_final = pd.Series(forced_exit, index=df.index)

    return entries, exits_final