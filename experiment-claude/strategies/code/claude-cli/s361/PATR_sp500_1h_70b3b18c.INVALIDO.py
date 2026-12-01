import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "n_tend": (10, 60, "int"),
    "z_desequilibrio": (0.3, 2.5, "float"),
    "hold_bars": (1, 3, "int"),
    "umbral_sesion": (-0.02, 0.02, "float"),
}


def _session_structures(df):
    """
    Construye, a partir únicamente del índice temporal (no del precio futuro),
    las estructuras de sesión necesarias: fecha de calendario, posición de
    la barra dentro de la sesión (0 = primera barra) y marca de última barra
    de la sesión. Nada de esto usa información de precio futura: solo usa la
    hora del propio timestamp de cada barra, que es conocida en tiempo real.
    """
    date_key = pd.Series(df.index.date, index=df.index)
    hour_s = pd.Series(df.index.hour, index=df.index)

    # posición de la barra dentro de la sesión (0,1,2,...) -> solo cuenta
    # barras ya vistas de ese mismo día, es puramente causal.
    bar_rank = date_key.groupby(date_key).cumcount()

    # última barra de la sesión = la de hora máxima observada ese día.
    # Es información de calendario (estructura de horario de negociación),
    # no una predicción sobre el precio futuro.
    max_hour_of_day = hour_s.groupby(date_key).transform("max")
    is_last_bar = hour_s == max_hour_of_day

    return date_key, bar_rank, is_last_bar


def indicators(df, n_vol, n_tend, z_desequilibrio, hold_bars, umbral_sesion):
    close = df["close"]
    open_ = df["open"]

    date_key, bar_rank, is_last_bar = _session_structures(df)

    # --- desequilibrio de la última hora de la sesión ---
    ret_hourly = close.pct_change()
    # sigma usa solo retornos horarios PREVIOS (shift(1), no shift(-1))
    sigma = ret_hourly.rolling(n_vol, min_periods=n_vol).std().shift(1)
    z_last_hour = ret_hourly / sigma

    # --- retorno de la sesión completa ya cerrada (open de la sesión -> close actual) ---
    session_open = open_.groupby(date_key).transform("first")
    session_return = close / session_open - 1.0

    # --- tendencia de medio plazo sobre cierres de sesión (solo en la última barra) ---
    daily_closes = close[is_last_bar]
    sma_sessions = daily_closes.rolling(n_tend, min_periods=n_tend).mean()
    sma_session_full = sma_sessions.reindex(close.index)

    out = pd.DataFrame(index=df.index)
    out["bar_rank"] = bar_rank.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["ret_hourly"] = ret_hourly
    out["sigma_hourly"] = sigma
    out["z_last_hour"] = z_last_hour
    out["session_return"] = session_return
    out["session_close"] = daily_closes.reindex(close.index)
    out["sma_session"] = sma_session_full
    out["hold_bars_param"] = float(hold_bars)
    out["umbral_sesion_param"] = float(umbral_sesion)
    return out


def generate_signals(df, n_vol, n_tend, z_desequilibrio, hold_bars, umbral_sesion):
    close = df["close"]
    ind = indicators(df, n_vol, n_tend, z_desequilibrio, hold_bars, umbral_sesion)

    is_last_bar = ind["is_last_bar"] > 0.5
    bar_rank = ind["bar_rank"]

    # (1) desequilibrio vendedor real en la última hora de la sesión
    imbalance_cond = is_last_bar & (ind["z_last_hour"] < -z_desequilibrio)

    # (2) tendencia de medio plazo alcista: close de cierre de sesión > SMA de cierres de sesión
    trend_cond = close > ind["sma_session"]

    # (3) la sesión completa ya cerrada se vació de compradores discrecionales
    session_cond = ind["session_return"] < umbral_sesion

    entries = (imbalance_cond & trend_cond & session_cond).fillna(False)

    # Salida: al cierre de la barra hold_bars de la sesión siguiente
    # (bar_rank es 0-indexado, hold_bars=1 -> primera barra de la sesión siguiente)
    exits = (bar_rank == (hold_bars - 1)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits