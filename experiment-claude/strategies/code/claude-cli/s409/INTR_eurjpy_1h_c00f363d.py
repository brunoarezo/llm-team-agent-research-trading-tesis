import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "rango_mult": (0.5, 2.0, "float"),
    "rango_len": (10, 120, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, rango_mult, rango_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_prev = close.pct_change()
    rango_barra = (high - low)
    rango_media = rango_barra.rolling(window=rango_len, min_periods=rango_len).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_prev"] = ret_prev
    out["rango_barra"] = rango_barra
    out["rango_media"] = rango_media
    out["rango_ratio"] = rango_barra / rango_media
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, rango_mult, rango_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ret_prev_bar = close.pct_change()
    rango_barra = (high - low)
    rango_media = rango_barra.rolling(window=rango_len, min_periods=rango_len).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    es_hora_entrada = hora == hora_entrada

    # Condiciones evaluadas sobre la barra inmediatamente anterior (ya cerrada)
    ret_prev_shifted = ret_prev_bar.shift(1)
    rango_barra_shifted = rango_barra.shift(1)
    rango_media_shifted = rango_media.shift(1)

    condicion_retorno = ret_prev_shifted <= 0
    condicion_rango = rango_barra_shifted <= (rango_mult * rango_media_shifted)

    entries = es_hora_entrada & condicion_retorno & condicion_rango
    entries = entries.fillna(False)

    # Salida: hold_bars barras después de cada entrada
    entries_idx = np.where(entries.values)[0]
    exits_arr = np.zeros(n, dtype=bool)
    for idx in entries_idx:
        exit_idx = idx + hold_bars
        if exit_idx < n:
            exits_arr[exit_idx] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits