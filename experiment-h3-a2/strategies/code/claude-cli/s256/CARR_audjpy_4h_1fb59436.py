import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_lento": (80, 250, "int"),
    "sma_rapido": (5, 25, "int"),
    "vol_n": (10, 40, "int"),
    "vol_pct": (0.30, 0.75, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, sma_lento, sma_rapido, vol_n, vol_pct, hold_max):
    close = df["close"]

    sma_lenta = close.rolling(sma_lento).mean()
    sma_rapida = close.rolling(sma_rapido).mean()

    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(vol_n).std()
    vol_umbral = vol_real.rolling(250, min_periods=vol_n).quantile(vol_pct)

    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    media_ganancia = ganancia.rolling(sma_rapido).mean()
    media_perdida = perdida.rolling(sma_rapido).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50.0)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["vol_realizada"] = vol_real
    out["vol_umbral"] = vol_umbral
    out["rsi_rapido"] = rsi
    return out


def generate_signals(df, sma_lento, sma_rapido, vol_n, vol_pct, hold_max):
    close = df["close"]
    ind = indicators(df, sma_lento, sma_rapido, vol_n, vol_pct, hold_max)

    carry_vigor = close > ind["sma_lenta"]
    calma = ind["vol_realizada"] < ind["vol_umbral"]
    retroceso = (close < ind["sma_rapida"]) | (ind["rsi_rapido"] < 45.0)

    señal_entrada = carry_vigor & calma & retroceso
    señal_entrada = señal_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    sma_rapida_vals = ind["sma_rapida"].values
    sma_lenta_vals = ind["sma_lenta"].values
    entrada_vals = señal_entrada.values

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            c = close_vals[i]
            sr = sma_rapida_vals[i]
            sl = sma_lenta_vals[i]

            salida = False
            if not np.isnan(sr) and c > sr:
                salida = True
            elif not np.isnan(sl) and c < sl:
                salida = True
            elif barras_en_posicion >= hold_max:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits