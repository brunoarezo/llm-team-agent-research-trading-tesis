import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_len": (40, 160, "int"),
    "exp_tics": (1.0, 2.5, "float"),
    "salida_len": (10, 60, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, canal_len, exp_tics, salida_len, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    canal_max = high.rolling(canal_len).max().shift(1)
    canal_min_salida = low.rolling(salida_len).min().shift(1)

    vol_media_corta = volume.rolling(5).mean()
    vol_media_canal = volume.rolling(canal_len).mean()
    ratio_volumen = vol_media_corta / vol_media_canal

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_salida"] = canal_min_salida
    out["vol_media_corta"] = vol_media_corta
    out["vol_media_canal"] = vol_media_canal
    out["ratio_volumen"] = ratio_volumen
    out["atr14"] = atr14
    out["umbral_expansion"] = exp_tics
    return out


def generate_signals(df, canal_len, exp_tics, salida_len, stop_atr):
    close = df["close"]
    ind = indicators(df, canal_len, exp_tics, salida_len, stop_atr)

    ruptura_canal = close > ind["canal_max"]
    expansion_actividad = ind["ratio_volumen"] > exp_tics

    entries = (ruptura_canal & expansion_actividad).fillna(False)

    salida_canal = close < ind["canal_min_salida"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    max_desde_entrada = -np.inf

    close_vals = close.to_numpy()
    atr_vals = ind["atr14"].to_numpy()
    entries_vals = entries.to_numpy()
    salida_canal_vals = salida_canal.to_numpy()
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion and entries_vals[i]:
            en_posicion = True
            max_desde_entrada = close_vals[i]
            continue

        if en_posicion:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            atr_i = atr_vals[i]
            stop_dinamico = (
                (max_desde_entrada - close_vals[i]) >= stop_atr * atr_i
                if not np.isnan(atr_i)
                else False
            )

            if salida_canal_vals[i] or stop_dinamico:
                exits_vals[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits