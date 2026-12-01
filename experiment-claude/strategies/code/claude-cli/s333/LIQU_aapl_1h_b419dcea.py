import pandas as pd
import numpy as np

PARAM_SPACE = {
    "loc_umbral": (0.10, 0.35, "float"),
    "rango_mult": (1.05, 2.0, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "lookback": (10, 30, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, loc_umbral, rango_mult, vol_mult, lookback, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_seguro = rango.replace(0, np.nan)

    close_loc = (close - low) / rango_seguro

    rango_media = rango.rolling(lookback, min_periods=lookback).mean()
    vol_media = volume.rolling(lookback, min_periods=lookback).mean()

    rango_ratio = rango / rango_media
    vol_ratio = volume / vol_media

    session_date = df.index.normalize()
    session_date = pd.Series(session_date, index=df.index)
    es_primera_barra = session_date.ne(session_date.shift(1))

    out = pd.DataFrame(index=df.index)
    out["close_loc"] = close_loc
    out["rango"] = rango
    out["rango_media"] = rango_media
    out["rango_ratio"] = rango_ratio
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["es_primera_barra"] = es_primera_barra.astype(float)
    out["signal_high"] = high

    return out


def generate_signals(df, loc_umbral, rango_mult, vol_mult, lookback, hold_bars):
    ind = indicators(df, loc_umbral, rango_mult, vol_mult, lookback, hold_bars)

    close_loc = ind["close_loc"]
    rango_ratio = ind["rango_ratio"]
    vol_ratio = ind["vol_ratio"]
    es_primera_barra = ind["es_primera_barra"].astype(bool)
    signal_high = ind["signal_high"]

    session_date = df.index.normalize()
    session_date = pd.Series(session_date, index=df.index)
    es_ultima_barra = session_date.ne(session_date.shift(-1))
    es_ultima_barra = es_ultima_barra.fillna(True)

    condicion_senal = (
        (close_loc < loc_umbral)
        & (rango_ratio > rango_mult)
        & (vol_ratio > vol_mult)
        & (~es_primera_barra)
    )
    condicion_senal = condicion_senal.fillna(False)

    entries = condicion_senal.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_transcurridas = 0
    high_senal_actual = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas += 1
            precio_actual_high = df["high"].iat[i]

            debe_salir = False
            if barras_transcurridas >= hold_bars:
                debe_salir = True
            if not np.isnan(high_senal_actual) and precio_actual_high > high_senal_actual:
                debe_salir = True
            if bool(es_ultima_barra.iat[i]):
                debe_salir = True

            if debe_salir:
                exits.iat[i] = True
                en_posicion = False
                barras_transcurridas = 0
                high_senal_actual = np.nan

        if not en_posicion and bool(entries.iat[i]):
            en_posicion = True
            barras_transcurridas = 0
            idx_senal = i - 1
            if idx_senal >= 0:
                high_senal_actual = signal_high.iat[idx_senal]
            else:
                high_senal_actual = np.nan

    return entries, exits