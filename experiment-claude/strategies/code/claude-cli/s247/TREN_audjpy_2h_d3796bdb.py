import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "persist": (2, 20, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, ma_rapida, ma_lenta, persist, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(window=ma_rapida, min_periods=ma_rapida).mean()
    sma_lenta = close.rolling(window=ma_lenta, min_periods=ma_lenta).mean()

    cruce_alcista = (sma_rapida > sma_lenta).astype(int)
    barras_consecutivas = cruce_alcista.groupby(
        (cruce_alcista != cruce_alcista.shift()).cumsum()
    ).cumsum()
    barras_consecutivas = barras_consecutivas.where(cruce_alcista == 1, 0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["barras_consecutivas"] = barras_consecutivas
    out["atr"] = atr
    out["close"] = close
    return out


def generate_signals(df, ma_rapida, ma_lenta, persist, atr_mult):
    ind = indicators(df, ma_rapida, ma_lenta, persist, atr_mult)
    close = df["close"]

    tendencia_sostenida = ind["barras_consecutivas"] >= persist
    precio_sobre_rapida = close > ind["sma_rapida"]
    entries = (tendencia_sostenida & precio_sobre_rapida).fillna(False)

    cruce_bajista = (ind["sma_rapida"] < ind["sma_lenta"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    maximo_operacion = np.nan
    close_vals = close.values
    atr_vals = ind["atr"].values
    cruce_bajista_vals = cruce_bajista.values
    entries_vals = entries.values

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                precio_entrada = close_vals[i]
                maximo_operacion = close_vals[i]
        else:
            if close_vals[i] > maximo_operacion:
                maximo_operacion = close_vals[i]

            atr_actual = atr_vals[i]
            trailing_roto = False
            if not np.isnan(atr_actual):
                nivel_trailing = maximo_operacion - atr_mult * atr_actual
                trailing_roto = close_vals[i] < nivel_trailing

            salida = bool(cruce_bajista_vals[i]) or trailing_roto

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                maximo_operacion = np.nan

    entries = entries & (~exits)

    return entries, exits