import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_rango": (1.2, 3.5, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_n, k_rango, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    vol_media = volume.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    es_bajista = close < open_
    rango_extremo = bar_range > (k_rango * atr)
    volumen_alto = volume > (vol_mult * vol_media)

    capitulacion = es_bajista & rango_extremo & volumen_alto

    capitulacion_prev = capitulacion.shift(1).fillna(False).astype(bool)
    high_capitulacion_prev = high.shift(1)
    low_capitulacion_prev = low.shift(1)
    close_capitulacion_prev = close.shift(1)
    vol_media_prev = vol_media.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_media"] = vol_media
    out["bar_range"] = bar_range
    out["capitulacion"] = capitulacion.astype(float)
    out["capitulacion_prev"] = capitulacion_prev.astype(float)
    out["high_capitulacion_prev"] = high_capitulacion_prev
    out["low_capitulacion_prev"] = low_capitulacion_prev
    out["close_capitulacion_prev"] = close_capitulacion_prev
    out["volumen_contraido"] = (volume < vol_media).astype(float)
    out["mantiene_nivel"] = (close >= close_capitulacion_prev).astype(float)

    return out


def generate_signals(df, atr_n, k_rango, vol_mult, hold_bars):
    ind = indicators(df, atr_n, k_rango, vol_mult, hold_bars)

    close = df["close"]
    volume = df["volume"]

    capitulacion_prev = ind["capitulacion_prev"].astype(bool)
    volumen_contraido = ind["volumen_contraido"].astype(bool)
    mantiene_nivel = ind["mantiene_nivel"].astype(bool)

    entradas_raw = capitulacion_prev & volumen_contraido & mantiene_nivel
    entradas_raw = entradas_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    nivel_objetivo = np.nan
    nivel_invalidacion = np.nan

    entradas_arr = entradas_raw.to_numpy()
    high_cap_arr = ind["high_capitulacion_prev"].to_numpy()
    low_cap_arr = ind["low_capitulacion_prev"].to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False

            if not np.isnan(nivel_objetivo) and close_arr[i] >= nivel_objetivo:
                salida = True
            elif not np.isnan(nivel_invalidacion) and close_arr[i] < nivel_invalidacion:
                salida = True
            elif barras_en_posicion >= hold_bars:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_objetivo = np.nan
                nivel_invalidacion = np.nan
            continue

        if entradas_arr[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0
            nivel_objetivo = high_cap_arr[i]
            nivel_invalidacion = low_cap_arr[i]

    return entries, exits