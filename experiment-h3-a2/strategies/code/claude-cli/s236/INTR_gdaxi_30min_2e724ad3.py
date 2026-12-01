import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.0, 4.0, "float"),
    "hold_bars": (2, 10, "int"),
    "umbral_posicion": (0.5, 0.9, "float"),
    "vol_lookback": (10, 40, "int"),
}


def indicators(df, vol_mult, hold_bars, umbral_posicion, vol_lookback):
    idx = df.index

    # Marca la primera barra de cada sesion (arranca en hora_apertura)
    dates = pd.Series(idx.date, index=idx)
    is_first_bar = ~dates.duplicated(keep="first")

    # Posicion del cierre dentro de su propio rango (tercio superior si es alta)
    rng = df["high"] - df["low"]
    rng_safe = rng.where(rng > 0, np.nan)
    pos_in_range = (df["close"] - df["low"]) / rng_safe

    # Retorno de la propia barra
    bar_return = df["close"] / df["open"] - 1.0

    # Serie de volumenes SOLO de las barras de apertura, en orden cronologico
    first_bar_volume = df["volume"].where(is_first_bar)
    fb_vol = first_bar_volume.dropna()

    # Mediana de las ultimas `vol_lookback` sesiones previas (excluye la sesion actual)
    fb_vol_median_prev = fb_vol.shift(1).rolling(vol_lookback, min_periods=5).median()
    vol_median_full = fb_vol_median_prev.reindex(df.index)

    vol_ratio = df["volume"] / vol_median_full

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["pos_in_range"] = pos_in_range
    out["bar_return"] = bar_return
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, vol_mult, hold_bars, umbral_posicion, vol_lookback):
    ind = indicators(df, vol_mult, hold_bars, umbral_posicion, vol_lookback)

    is_first_bar = ind["is_first_bar"] > 0.5

    # Condicion evaluada SOBRE la barra de apertura ya cerrada
    condition = (
        (ind["pos_in_range"] >= umbral_posicion)
        & (ind["bar_return"] > 0.0)
        & (ind["vol_ratio"] > vol_mult)
        & is_first_bar
    )
    condition = condition.fillna(False)

    # La entrada se ejecuta en la barra SIGUIENTE a la de apertura (dato ya cerrado)
    entries = condition.shift(1).fillna(False).astype(bool)

    # Minimo de la barra de apertura, propagado hacia adelante dentro de la misma sesion
    session_id = is_first_bar.cumsum()
    opening_low = df["low"].where(is_first_bar)
    opening_low_ffill = opening_low.groupby(session_id).transform(lambda s: s.ffill())

    # Salida por tiempo: hold_bars barras despues de cada entrada
    exits_time = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: cierre por debajo del minimo de la barra de apertura
    exits_stop = (df["close"] < opening_low_ffill).fillna(False)

    exits = (exits_time | exits_stop).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits