import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_n": (5, 30, "int"),       # ancho del canal de compresion (numero de barras)
    "pct": (0.05, 0.40, "float"),   # percentil (0-1) del rango normalizado que define compresion
    "pct_window": (100, 300, "int"),# ventana de observaciones para calcular el percentil de R
    "hold_bars": (5, 40, "int"),    # barras maximas en posicion
}


def _prev_session_return(df):
    """
    Retorno cierre-a-cierre de la sesion (dia de calendario) anterior YA
    materializada. Para las barras del dia d devuelve el retorno del dia
    d-1 respecto al dia d-2, que ya esta completamente cerrado antes de
    que empiece el dia d. No usa ninguna informacion del propio dia d.
    """
    dates = df.index.normalize()
    daily_close = df["close"].groupby(dates).last()
    daily_ret = daily_close.pct_change()
    prev_session_ret_daily = daily_ret.shift(1)
    mapped = prev_session_ret_daily.reindex(dates)
    mapped.index = df.index
    return mapped


def indicators(df, comp_n, pct, pct_window, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de compresion en la propia barra k (ventana de comp_n barras
    # cerradas terminando en k, incluida k).
    range_high = high.rolling(comp_n, min_periods=comp_n).max()
    range_low = low.rolling(comp_n, min_periods=comp_n).min()
    r_norm = (range_high - range_low) / close

    # Umbral de compresion: percentil `pct` de R sobre sus ultimas
    # pct_window observaciones (causal, solo pasado).
    r_threshold = r_norm.rolling(pct_window, min_periods=pct_window).quantile(pct)

    # Techo del canal usando solo las comp_n barras PREVIAS a k (excluye k),
    # para exigir un quiebre genuino del cierre de k sobre ese techo previo.
    channel_high_prior = range_high.shift(1)

    # Minimo de las ultimas 3 barras cerradas (para el trailing stop).
    roll_min3 = low.rolling(3, min_periods=3).min()

    prev_session_ret = _prev_session_return(df)

    out = pd.DataFrame(index=df.index)
    out["r_norm"] = r_norm
    out["r_threshold"] = r_threshold
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["channel_high_prior"] = channel_high_prior
    out["roll_min3"] = roll_min3
    out["prev_session_ret"] = prev_session_ret
    return out


def generate_signals(df, comp_n, pct, pct_window, hold_bars):
    ind = indicators(df, comp_n, pct, pct_window, hold_bars)

    close = df["close"].to_numpy()

    r_norm = ind["r_norm"].to_numpy()
    r_threshold = ind["r_threshold"].to_numpy()
    channel_high_prior = ind["channel_high_prior"].to_numpy()
    range_low = ind["range_low"].to_numpy()
    roll_min3 = ind["roll_min3"].to_numpy()
    prev_session_ret = ind["prev_session_ret"].to_numpy()

    # Condiciones evaluadas en la barra k (todas con datos cerrados hasta k).
    compression_k = np.where(np.isnan(r_norm) | np.isnan(r_threshold),
                              False, r_norm < r_threshold)
    breakout_k = np.where(np.isnan(close) | np.isnan(channel_high_prior),
                           False, close > channel_high_prior)
    session_ok_k = np.where(np.isnan(prev_session_ret), False, prev_session_ret > 0)

    signal_k = compression_k & breakout_k & session_ok_k

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    channel_low_active = np.nan

    for t in range(1, n):
        # 1) Gestion de salida de una posicion abierta, usando datos de la
        #    barra t ya cerrada.
        if in_position:
            bars_held = t - entry_bar
            close_t = close[t]

            exit_cond = False
            if not np.isnan(channel_low_active) and close_t < channel_low_active:
                exit_cond = True
            elif bars_held >= hold_bars:
                exit_cond = True
            elif not np.isnan(roll_min3[t]) and close_t < roll_min3[t]:
                exit_cond = True

            if exit_cond:
                exits[t] = True
                in_position = False
                channel_low_active = np.nan

        # 2) Entrada en la barra siguiente a la senal detectada en k = t-1.
        if not in_position and signal_k[t - 1]:
            entries[t] = True
            in_position = True
            entry_bar = t
            channel_low_active = range_low[t - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s