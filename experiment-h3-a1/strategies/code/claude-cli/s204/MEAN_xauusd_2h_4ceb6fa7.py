import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (80, 250, "int"),
    "f_volumen": (0.60, 1.00, "float"),
    "hold_bars": (2, 12, "int"),
    "atr_periodo": (7, 28, "int"),
    "atr_mult": (0.2, 1.5, "float"),
}


def indicators(df, n_tendencia, f_volumen, hold_bars, atr_periodo, atr_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bajista = close < open_
    bajista_prev = bajista.shift(1)

    dos_bajistas = bajista & bajista_prev.fillna(False)

    vol_prev = volume.shift(1)
    ratio_volumen = volume / vol_prev

    media_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    en_tendencia_alcista = close > media_tendencia

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["bajista"] = bajista
    out["dos_bajistas"] = dos_bajistas
    out["ratio_volumen"] = ratio_volumen
    out["media_tendencia"] = media_tendencia
    out["en_tendencia_alcista"] = en_tendencia_alcista
    out["atr"] = atr
    out["umbral_volumen"] = f_volumen
    return out


def generate_signals(df, n_tendencia, f_volumen, hold_bars, atr_periodo, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n_tendencia, f_volumen, hold_bars, atr_periodo, atr_mult)

    condicion_entrada = (
        ind["dos_bajistas"]
        & (ind["ratio_volumen"] < f_volumen)
        & ind["en_tendencia_alcista"]
        & ind["media_tendencia"].notna()
        & ind["atr"].notna()
        & ind["ratio_volumen"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    condicion_arr = condicion_entrada.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    high_entrada = np.nan
    low_entrada = np.nan
    atr_entrada = np.nan

    for t in range(n):
        if not en_posicion:
            if condicion_arr[t]:
                entries_arr[t] = True
                en_posicion = True
                barra_entrada = t
                high_entrada = high_arr[t]
                low_entrada = low_arr[t]
                atr_entrada = atr_arr[t]
        else:
            barras_transcurridas = t - barra_entrada
            salir = False

            if close_arr[t] > high_entrada:
                salir = True
            elif barras_transcurridas >= hold_bars:
                salir = True
            elif not np.isnan(atr_entrada) and close_arr[t] < (low_entrada - atr_mult * atr_entrada):
                salir = True

            if salir:
                exits_arr[t] = True
                en_posicion = False
                barra_entrada = -1
                high_entrada = np.nan
                low_entrada = np.nan
                atr_entrada = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits