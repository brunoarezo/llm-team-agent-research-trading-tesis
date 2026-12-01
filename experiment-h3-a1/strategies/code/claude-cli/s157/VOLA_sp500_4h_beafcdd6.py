import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "tendencia_n": (20, 100, "int"),
    "atr_stop": (1.0, 4.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, rango_n, exp_mult, tendencia_n, atr_stop, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    rango = high - low
    rango_medio = rango.rolling(rango_n).mean()

    bajista = close < open_
    dos_bajistas = bajista & bajista.shift(1)

    expansion = rango > (exp_mult * rango_medio)

    sma_tendencia = close.rolling(tendencia_n).mean()
    bajo_tendencia = close < sma_tendencia

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["expansion"] = expansion.astype(float)
    out["dos_bajistas"] = dos_bajistas.astype(float)
    out["sma_tendencia"] = sma_tendencia
    out["bajo_tendencia"] = bajo_tendencia.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, rango_n, exp_mult, tendencia_n, atr_stop, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, rango_n, exp_mult, tendencia_n, atr_stop, hold_bars)

    bajista = close < open_
    dos_bajistas = bajista & bajista.shift(1)
    expansion = ind["expansion"] > 0.5
    bajo_tendencia = ind["bajo_tendencia"] > 0.5

    señal_entrada = dos_bajistas & expansion & bajo_tendencia
    señal_entrada = señal_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada_idx = -1
    high_entrada = np.nan
    precio_entrada = np.nan
    atr_entrada = np.nan

    close_vals = close.values
    high_vals = high.values
    atr_vals = ind["atr"].values

    for i in range(n):
        if not en_posicion:
            if señal_entrada.iloc[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada_idx = i
                high_entrada = high_vals[i]
                precio_entrada = close_vals[i]
                atr_entrada = atr_vals[i]
        else:
            barras_transcurridas = i - barra_entrada_idx
            salida_objetivo = close_vals[i] > high_entrada
            salida_tiempo = barras_transcurridas >= hold_bars
            stop_precio = precio_entrada - atr_stop * atr_entrada
            salida_stop = close_vals[i] < stop_precio

            if salida_objetivo or salida_tiempo or salida_stop:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada_idx = -1
                high_entrada = np.nan
                precio_entrada = np.nan
                atr_entrada = np.nan

    return entries, exits