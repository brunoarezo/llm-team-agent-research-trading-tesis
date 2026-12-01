import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "P": (2, 8, "int"),
    "C": (0.4, 1.5, "float"),
    "N": (5, 30, "int"),
}


def _session_id(index):
    # Cada sesión de EE. UU. se identifica por su fecha (asume índice tz-aware o naive en UTC)
    return index.normalize()


def indicators(df, P, C, N):
    idx = df.index
    session = _session_id(idx)

    minutes = idx.hour * 60 + idx.minute
    us_open_min = 13 * 60 + 30  # 13:30 UTC

    is_us_bar = minutes >= us_open_min

    # posición de la barra dentro de la sesión (solo contando barras >= apertura US)
    df_tmp = pd.DataFrame(index=idx)
    df_tmp["session"] = session
    df_tmp["is_us_bar"] = is_us_bar
    df_tmp["bar_num"] = df_tmp.groupby("session")["is_us_bar"].cumsum()
    df_tmp.loc[~is_us_bar, "bar_num"] = 0

    in_opening_range = is_us_bar & (df_tmp["bar_num"] <= P) & (df_tmp["bar_num"] >= 1)

    high_masked = df["high"].where(in_opening_range)
    low_masked = df["low"].where(in_opening_range)

    # máximo y mínimo acumulado del rango de apertura dentro de cada sesión, propagado al resto de la sesión
    or_high_running = high_masked.groupby(session).cummax()
    or_low_running = low_masked.groupby(session).cummin()

    or_high = or_high_running.groupby(session).ffill()
    or_low = or_low_running.groupby(session).ffill()

    or_width = or_high - or_low
    or_mid = (or_high + or_low) / 2.0

    # ATR de N días calculado sobre barras diarias reconstruidas (true range diario), sin usar el futuro
    daily_high = df["high"].groupby(session).transform("max")
    daily_low = df["low"].groupby(session).transform("max") * 0  # placeholder evitado abajo

    # Construimos serie diaria propiamente para el ATR, usando solo días ya cerrados
    daily = df.groupby(session).agg(d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last"))
    prev_close = daily["d_close"].shift(1)
    tr = pd.concat([
        daily["d_high"] - daily["d_low"],
        (daily["d_high"] - prev_close).abs(),
        (daily["d_low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_daily = tr.rolling(window=N, min_periods=N).mean()
    # Se usa el ATR conocido hasta el día ANTERIOR (evita usar el rango del día en curso)
    atr_daily_shifted = atr_daily.shift(1)

    atr_mapped = session.map(atr_daily_shifted)
    atr_mapped = pd.Series(atr_mapped, index=idx)

    out = pd.DataFrame(index=idx)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_width"] = or_width
    out["or_mid"] = or_mid
    out["atr_n"] = atr_mapped
    out["is_us_bar"] = is_us_bar
    out["bar_num"] = df_tmp["bar_num"]
    out["is_opening_range_bar"] = in_opening_range
    out["is_narrow_range"] = or_width < (C * atr_mapped)

    return out


def generate_signals(df, P, C, N):
    ind = indicators(df, P, C, N)
    idx = df.index
    session = _session_id(idx)

    is_us_bar = ind["is_us_bar"]
    bar_num = ind["bar_num"]
    or_high = ind["or_high"]
    or_mid = ind["or_mid"]
    is_narrow = ind["is_narrow_range"]

    # Solo se puede entrar en barras posteriores al rango de apertura, dentro de la sesión US, con rango angosto
    eligible_bar = is_us_bar & (bar_num > P)

    breakout = df["close"] > or_high
    entries = eligible_bar & is_narrow & breakout
    entries = entries.fillna(False)

    # Salida: cierre por debajo del punto medio del rango de apertura, o última barra US de la sesión
    is_last_us_bar = is_us_bar.groupby(session).transform(
        lambda s: s.index == s[s].index.max() if s.any() else pd.Series(False, index=s.index)
    )
    # El groupby.transform con función lambda que devuelve Series booleana no siempre alinea bien;
    # se recalcula de forma explícita y robusta:
    last_us_idx = idx.to_series().groupby(session).apply(
        lambda s: s[is_us_bar.loc[s.index]].max() if is_us_bar.loc[s.index].any() else pd.NaT
    )
    last_us_idx_mapped = session.map(last_us_idx)
    is_last_us_bar = pd.Series(idx == pd.Index(last_us_idx_mapped), index=idx)

    exit_midline = eligible_bar & (df["close"] < or_mid)
    exits = (exit_midline | is_last_us_bar).fillna(False)

    return entries.astype(bool), exits.astype(bool)