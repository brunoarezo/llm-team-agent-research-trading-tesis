import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2, 6, "int"),           # barras del retorno acumulado de sobreextension
    "z": (1.0, 3.0, "float"),     # umbral en desviaciones tipicas del retorno de k barras
    "sma_exit": (5, 20, "int"),   # SMA de salida por reversion a la media
    "h": (3, 20, "int"),          # barras maximas en posicion (salida por tiempo)
    "atr_mult": (0.5, 3.0, "float"),  # multiplicador de ATR(14) para el stop
}

_STD_WINDOW = 200   # ventana fija para estimar la volatilidad del retorno de k barras
_ATR_PERIOD = 14    # periodo fijo del ATR
_SESSION_START = 13  # UTC
_SESSION_END = 20    # UTC
_LOWER_THIRD = 0.33  # fraccion del rango de la barra que define "tercio inferior"


def indicators(df, k, z, sma_exit, h, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las ultimas k barras (usa solo pasado + presente)
    ret_k = close.pct_change(k)

    # Volatilidad de ese retorno estimada con datos pasados (rolling, sin centrar)
    ret_k_std = ret_k.rolling(_STD_WINDOW, min_periods=max(20, k * 5)).std()

    # Umbral dinamico de sobreextension
    threshold = -z * ret_k_std

    # Posicion del cierre dentro del rango de la propia barra (0 = low, 1 = high)
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # SMA de salida por reversion a la media
    sma = close.rolling(sma_exit, min_periods=sma_exit).mean()

    # ATR(14) para el stop, usando solo informacion hasta la barra actual
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    in_session = (hour >= _SESSION_START) & (hour <= _SESSION_END)

    out = pd.DataFrame(
        {
            "ret_k": ret_k,
            "ret_k_std": ret_k_std,
            "threshold": threshold,
            "close_pos_in_range": close_pos_in_range,
            "sma_exit": sma,
            "atr": atr,
            "in_session": in_session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, z, sma_exit, h, atr_mult):
    ind = indicators(df, k, z, sma_exit, h, atr_mult)

    close = df["close"].to_numpy()
    ret_k = ind["ret_k"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    close_pos = ind["close_pos_in_range"].to_numpy()
    sma = ind["sma_exit"].to_numpy()
    atr = ind["atr"].to_numpy()
    in_session = ind["in_session"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Condicion de entrada bruta, evaluable barra a barra (sin mirar al futuro)
    raw_entry = (
        ~np.isnan(ret_k)
        & ~np.isnan(threshold)
        & ~np.isnan(close_pos)
        & (ret_k < threshold)
        & (close_pos < _LOWER_THIRD)
        & in_session
    )

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            hit_sma = (not np.isnan(sma[i])) and close[i] >= sma[i]
            hit_time = bars_in_trade >= h
            hit_stop = (not np.isnan(atr[i])) and close[i] <= entry_price - atr_mult * atr[i]

            if hit_sma or hit_time or hit_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits