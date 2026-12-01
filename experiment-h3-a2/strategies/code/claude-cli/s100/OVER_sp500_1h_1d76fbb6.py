import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura": (8, 11, "int"),
    "hora_cierre": (14, 17, "int"),
    "n_trend": (20, 120, "int"),
    "n_vol": (10, 40, "int"),
    "n_vol_ref": (40, 150, "int"),
}


def _daily_close_series(df, hora_cierre):
    # Marca las barras cuya hora coincide con hora_cierre (cierre del contado EE.UU.)
    hours = df.index.hour
    is_close_bar = hours == hora_cierre
    # Serie diaria de cierres en esas barras, reindexada al índice original (ffill hacia adelante,
    # es decir, el valor solo se propaga desde la barra en que se conoció, nunca antes)
    close_at_close = df["close"].where(is_close_bar)
    daily_close_ffill = close_at_close.ffill()
    return is_close_bar, daily_close_ffill


def indicators(df, hora_apertura, hora_cierre, n_trend, n_vol, n_vol_ref):
    is_close_bar, daily_close_ffill = _daily_close_series(df, hora_cierre)

    # SMA sobre la serie de cierres diarios (propagada solo con info ya conocida)
    sma_trend = daily_close_ffill.rolling(n_trend, min_periods=n_trend).mean()

    # Retornos log diarios cierre-a-cierre, calculados solo en las barras de cierre
    # y luego propagados hacia adelante (dato ya conocido en ese instante).
    log_close = np.log(daily_close_ffill)
    daily_ret = log_close.diff()
    # Anulamos el "ruido" de las barras intermedias: solo tiene sentido un nuevo dato
    # de retorno diario cuando efectivamente estamos en una barra de cierre nueva.
    daily_ret_at_close = daily_ret.where(is_close_bar)
    daily_ret_ffill = daily_ret_at_close.ffill()

    realized_vol = daily_ret_ffill.rolling(n_vol, min_periods=n_vol).std()
    vol_median_ref = realized_vol.rolling(n_vol_ref, min_periods=n_vol_ref).median()

    out = pd.DataFrame(index=df.index)
    out["daily_close_ffill"] = daily_close_ffill
    out["sma_trend"] = sma_trend
    out["realized_vol"] = realized_vol
    out["vol_median_ref"] = vol_median_ref
    out["is_close_bar"] = is_close_bar
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_apertura, hora_cierre, n_trend, n_vol, n_vol_ref):
    ind = indicators(df, hora_apertura, hora_cierre, n_trend, n_vol, n_vol_ref)

    trend_ok = df["close"] > ind["sma_trend"]
    vol_ok = ind["realized_vol"] < ind["vol_median_ref"]

    entries = ind["is_close_bar"] & trend_ok & vol_ok
    entries = entries.fillna(False)

    # Salida: primera barra cuya hora coincide o supera hora_apertura de la sesión siguiente.
    hours = df.index.hour
    exits = pd.Series(hours >= hora_apertura, index=df.index)

    # No se puede salir en la misma barra en la que se entra (evita señal contradictoria
    # en el caso límite hora_cierre == hora_apertura).
    exits = exits & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits