import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d": (10, 90, "int"),      # concesion minima intrabarra, en puntos basicos sobre la apertura
    "h": (1, 2, "int"),        # barras de tenencia tras la entrada, dentro de la misma sesion
    "p": (0.10, 1.00, "float"),# fraccion superior del rango que debe recuperar el cierre (1.00 = brazo nulo)
    "g": (80, 260, "int"),     # objetivo de salida anticipada, en puntos basicos sobre el precio de entrada
}


def _session_key(df):
    # Clave de sesion causal: solo usa la fecha de la propia barra (informacion ya conocida en esa barra).
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return idx.normalize()
    return pd.to_datetime(idx).normalize()


def indicators(df, d, h, p, g):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session = _session_key(df)
    # Posicion dentro de la sesion contada hacia adelante desde el inicio: usa solo barras ya vistas
    # (cumcount es estrictamente causal: no requiere conocer cuantas barras tendra la sesion en total).
    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    bar_pos = bar_pos.groupby(session).rank(method="first").astype(int) - 1

    # Caida intrabarra respecto de la apertura, en puntos basicos (solo datos de la propia barra).
    safe_open = open_.where(open_ != 0, np.nan)
    dip_bps = (open_ - low) / safe_open * 10000.0

    # Nivel de cierre exigido para considerar "absorbida" la concesion: close >= high - p*(high-low).
    rng = high - low
    recup_level = high - p * rng

    is_second_bar = (bar_pos == 1).astype(int)

    cond_dip = dip_bps >= d
    cond_recup = close >= recup_level

    raw_entry = (is_second_bar.astype(bool)) & cond_dip & cond_recup

    # Precio de entrada propagado hacia adelante SOLO dentro de la misma sesion y SOLO desde la barra
    # de entrada en adelante (ffill es causal: usa el ultimo valor conocido hasta la barra actual).
    entry_price = close.where(raw_entry)
    entry_price_ffill = entry_price.groupby(session).ffill()

    target_price = entry_price_ffill * (1.0 + g / 10000.0)

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["dip_bps"] = dip_bps
    out["recup_level"] = recup_level
    out["is_second_bar"] = is_second_bar
    out["raw_entry_candidate"] = raw_entry.astype(int)
    out["entry_price_ffill"] = entry_price_ffill
    out["target_price"] = target_price
    return out


def generate_signals(df, d, h, p, g):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    session = _session_key(df)

    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    bar_pos = bar_pos.groupby(session).rank(method="first").astype(int) - 1
    is_second_bar = bar_pos == 1

    # Excluye explicitamente cualquier barra de las 00:00 (no existe en tsla, se preserva por generalidad).
    not_midnight = ~((df.index.hour == 0) & (df.index.minute == 0)) if isinstance(df.index, pd.DatetimeIndex) else pd.Series(True, index=df.index)

    safe_open = open_.where(open_ != 0, np.nan)
    dip_bps = (open_ - low) / safe_open * 10000.0
    rng = high - low
    recup_level = high - p * rng

    cond_dip = dip_bps >= d
    cond_recup = close >= recup_level

    entries = is_second_bar & cond_dip & cond_recup & not_midnight
    entries = entries.fillna(False)

    # Salida programada h barras despues de la entrada, confinada a la MISMA sesion: groupby+shift es
    # causal (desplaza una senal pasada hacia adelante) y pandas no permite que el desplazamiento
    # cruce el limite del grupo (da NaN/False fuera de la sesion de origen).
    entries_int = entries.astype(int)
    scheduled_exit = entries_int.groupby(session).shift(h)
    scheduled_exit = scheduled_exit.fillna(0).astype(bool)

    # Precio de entrada propagado solo hacia adelante dentro de la sesion desde la barra de entrada.
    entry_price = close.where(entries)
    entry_price_ffill = entry_price.groupby(session).ffill()
    target_price = entry_price_ffill * (1.0 + g / 10000.0)

    early_exit = (close >= target_price) & entry_price_ffill.notna() & (~entries) & not_midnight
    early_exit = early_exit.fillna(False)

    exits = (scheduled_exit | early_exit) & not_midnight
    exits = exits.fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits