import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_window": (3, 10, "int"),     # nº de barras desde la apertura americana que definen la ventana de entrada
    "k_sd": (0.3, 2.5, "float"),    # múltiplo de la desviación típica de retornos de sesión para el umbral de caída
    "n_vol": (5, 60, "int"),        # nº de sesiones (ya cerradas) usadas para estimar la volatilidad de sesión
    "n_ma": (3, 20, "int"),         # periodo de la media móvil corta usada como salida por recuperación
    "hold_bars": (2, 12, "int"),    # nº máximo de barras en posición antes de salir por tiempo
}


def _session_context(df):
    """Bloques auxiliares por sesión (día), sin usar información futura."""
    dates = pd.Series(df.index.date, index=df.index)
    grp = df.groupby(dates)

    # Posición de la barra dentro de la sesión (0 = apertura americana). Solo usa timestamps.
    bar_of_day = grp.cumcount()

    # Última barra de la sesión: identificado por calendario/timestamps, no por precios futuros.
    bars_left = grp.cumcount(ascending=False)
    is_last_bar = bars_left == 0

    # Apertura de la sesión: primer valor del grupo, disponible desde la primera barra en adelante.
    day_open = grp["open"].transform("first")

    # Retorno de sesión completa por día (open->close del día), calculado a nivel diario.
    day_open_s = grp["open"].first()
    day_close_s = grp["close"].last()
    day_ret = day_close_s / day_open_s - 1.0

    # Volatilidad histórica de sesión: solo sesiones ya cerradas (excluye la sesión en curso).
    day_vol = day_ret.rolling(window=int_or(0), min_periods=1).std() if False else None
    return dates, bar_of_day, is_last_bar, day_open, day_ret


def int_or(x):
    return x


def _daily_vol(dates, day_ret, n_vol):
    day_vol = day_ret.rolling(n_vol, min_periods=n_vol).std().shift(1)
    return dates.map(day_vol)


def indicators(df, n_window, k_sd, n_vol, n_ma, hold_bars):
    dates, bar_of_day, is_last_bar, day_open, day_ret = _session_context(df)
    vol_sesion = _daily_vol(dates, day_ret, n_vol)

    cum_ret_session = df["close"] / day_open - 1.0
    umbral_entrada = -k_sd * vol_sesion

    prev1_low = df["low"].shift(1)
    prev2_low = df["low"].shift(2)
    min_prev2 = pd.concat([prev1_low, prev2_low], axis=1).min(axis=1)
    dist_min = df["close"] - min_prev2

    ma_corta = df["close"].rolling(n_ma, min_periods=n_ma).mean()
    dist_ma = df["close"] - ma_corta

    out = pd.DataFrame(index=df.index)
    out["cum_ret_session"] = cum_ret_session
    out["vol_sesion"] = vol_sesion
    out["umbral_entrada"] = umbral_entrada
    out["min_prev2"] = min_prev2
    out["dist_min"] = dist_min
    out["ma_corta"] = ma_corta
    out["dist_ma"] = dist_ma
    out["bar_of_day"] = bar_of_day.astype(float)
    return out


def generate_signals(df, n_window, k_sd, n_vol, n_ma, hold_bars):
    dates, bar_of_day, is_last_bar, day_open, day_ret = _session_context(df)
    ind = indicators(df, n_window, k_sd, n_vol, n_ma, hold_bars)

    in_window = (bar_of_day >= 2) & (bar_of_day < n_window)
    cond_caida = ind["cum_ret_session"] < ind["umbral_entrada"]
    cond_giro = df["close"] > ind["min_prev2"]

    entries_raw = in_window & cond_caida & cond_giro
    entries = entries_raw.fillna(False).astype(bool)

    exit_ma = (df["close"] > ind["ma_corta"]).fillna(False)

    exit_hold = pd.Series(False, index=df.index)
    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_hold.iloc[target] = True

    exit_session_end = is_last_bar.fillna(False).astype(bool)

    exits = (exit_ma | exit_hold | exit_session_end).astype(bool)

    return entries, exits