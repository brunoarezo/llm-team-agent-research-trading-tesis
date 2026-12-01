import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (30, 150, "int"),
    "persist_n": (10, 60, "int"),
    "persist_frac": (0.5, 0.95, "float"),
    "stop_atr": (2.0, 8.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, persist_n, persist_frac, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    above_slow = (close > sma_lenta).astype(float)
    persist_ratio = above_slow.rolling(persist_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["persist_ratio"] = persist_ratio
    out["atr"] = atr
    out["persist_frac_umbral"] = persist_frac
    return out


def generate_signals(df, ma_rapida, ma_lenta, persist_n, persist_frac, stop_atr):
    close = df["close"]

    ind = indicators(df, ma_rapida, ma_lenta, persist_n, persist_frac, stop_atr)
    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    persist_ratio = ind["persist_ratio"]
    atr = ind["atr"]

    condicion_entrada = (
        (close > sma_lenta)
        & (sma_rapida > sma_lenta)
        & (persist_ratio >= persist_frac)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    max_close_en_operacion = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    cond_vals = condicion_entrada.values
    sma_rapida_vals = sma_rapida.values

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                max_close_en_operacion = close_vals[i]
        else:
            max_close_en_operacion = max(max_close_en_operacion, close_vals[i])

            salida_media = (
                not np.isnan(sma_rapida_vals[i]) and close_vals[i] < sma_rapida_vals[i]
            )

            atr_actual = atr_vals[i]
            salida_stop = False
            if not np.isnan(atr_actual):
                umbral_stop = max_close_en_operacion - stop_atr * atr_actual
                salida_stop = close_vals[i] < umbral_stop

            if salida_media or salida_stop:
                exits.iloc[i] = True
                en_posicion = False
                max_close_en_operacion = -np.inf

    return entries, exits