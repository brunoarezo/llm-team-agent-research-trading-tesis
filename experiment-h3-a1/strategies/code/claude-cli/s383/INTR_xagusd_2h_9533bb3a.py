import pandas as pd
import numpy as np

PARAM_SPACE = {
    "media_len": (10, 40, "int"),
    "pend_len": (3, 15, "int"),
    "atr_len": (8, 30, "int"),
    "rango_mult": (0.8, 2.5, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, media_len, pend_len, atr_len, rango_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(media_len, min_periods=media_len).mean()
    media_prev = media.shift(pend_len)
    pendiente = media - media_prev

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    rango_prev = (high - low).shift(1)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["pendiente"] = pendiente
    out["atr"] = atr
    out["rango_prev"] = rango_prev
    out["umbral_rango"] = atr * rango_mult
    return out


def generate_signals(df, media_len, pend_len, atr_len, rango_mult, hold_bars):
    ind = indicators(df, media_len, pend_len, atr_len, rango_mult, hold_bars)

    hora = df.index.hour
    bloque_horario = (hora == 10) | (hora == 12)

    pendiente_positiva = ind["pendiente"] > 0
    sin_expansion = ind["rango_prev"] < ind["umbral_rango"]

    entries = bloque_horario & pendiente_positiva & sin_expansion
    entries = entries.fillna(False)

    low_prev_entrada = df["low"].shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    low_arr = df["low"].to_numpy()
    low_prev_entrada_arr = low_prev_entrada.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    stop_level = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            hit_stop = (not np.isnan(stop_level)) and (low_arr[i] < stop_level)
            time_exit = bars_in_pos >= hold_bars
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                stop_level = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            stop_level = low_prev_entrada_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits