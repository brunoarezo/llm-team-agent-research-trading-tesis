import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_down": (0.3, 3.0, "float"),
    "k_stop": (0.5, 4.0, "float"),
    "hold_bars": (1, 8, "int"),
}

_ATR_PERIOD = 20   # constante, ATR(20) tal como fija la idea
_CAP_UP = 2.5      # constante, tope superior de disloc


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _postpone_from_hour0(signal, hour):
    # Si una señal cae en la barra de hora 00:00 (no operable), se traslada
    # una barra adelante (hora 04:00). Solo usa información ya conocida en
    # la barra destino, sin mirar al futuro.
    signal = signal.fillna(False)
    is_h0 = hour == 0
    stuck = signal & is_h0
    moved = stuck.shift(1).fillna(False)
    result = (signal & ~is_h0) | moved
    return result.fillna(False)


def _execute_next_bar(signal, hour):
    # Toda señal evaluada al cierre de una barra se ejecuta en la apertura
    # de la barra siguiente; si esa barra siguiente es la de hora 00:00,
    # se posterga a la apertura de la barra de hora 04:00.
    next_bar = signal.shift(1).fillna(False)
    return _postpone_from_hour0(next_bar, hour)


def indicators(df, k_down, k_stop, hold_bars):
    hour = df.index.hour

    tr = _true_range(df)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    atrpct = atr / df["close"]

    is_h08 = hour == 8

    # A: cierre de la barra de hora 16 del día de bróker anterior.
    # En una grilla regular de 4h (00,04,08,12,16,20) hay exactamente 4
    # barras entre la de hora 16 y la de hora 08 siguiente.
    A_raw = df["close"].shift(4)
    A_level = A_raw.where(is_h08)
    A_level = A_level.ffill()

    B = df["close"]

    disloc = -np.log(B / A_level) / atrpct
    disloc = disloc.where(is_h08)
    disloc_eval = disloc.ffill()  # valor vigente de la última medición en hora 08

    entry_cond_h08 = is_h08 & (disloc >= k_down) & (disloc <= _CAP_UP)
    entries_raw = _execute_next_bar(entry_cond_h08.fillna(False), hour)

    entry_atr = atr.where(entries_raw)
    entry_price = df["open"].where(entries_raw)
    stop_price_raw = entry_price - k_stop * entry_atr
    stop_price = stop_price_raw.ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atrpct"] = atrpct
    out["A_level"] = A_level
    out["B_close"] = B
    out["disloc"] = disloc_eval
    out["stop_price"] = stop_price
    out["entry_signal_raw"] = entries_raw.astype(float)
    return out


def generate_signals(df, k_down, k_stop, hold_bars):
    hour = df.index.hour

    tr = _true_range(df)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    atrpct = atr / df["close"]

    is_h08 = hour == 8

    A_raw = df["close"].shift(4)
    A_level = A_raw.where(is_h08)
    A_level = A_level.ffill()

    B = df["close"]
    disloc = -np.log(B / A_level) / atrpct

    entry_cond_h08 = is_h08 & (disloc >= k_down) & (disloc <= _CAP_UP)
    entry_cond_h08 = entry_cond_h08.fillna(False)

    entries = _execute_next_bar(entry_cond_h08, hour)

    # --- Salidas ---

    # (a) Relleno de la dislocación: close >= A (nivel congelado del día).
    fill_cond = df["close"] >= A_level
    fill_cond = fill_cond.fillna(False)
    fill_exit = _execute_next_bar(fill_cond, hour)

    # (b) Invalidación: stop estático fijado en la barra de entrada.
    entry_atr = atr.where(entries)
    entry_price = df["open"].where(entries)
    stop_price_raw = entry_price - k_stop * entry_atr
    stop_price = stop_price_raw.ffill()

    stop_breach = df["low"] <= stop_price
    stop_breach = stop_breach.fillna(False) & stop_price.notna()

    # Se ejecuta dentro de la misma barra en que perfora (en el nivel de
    # stop, o en la apertura si abre por debajo); si la perforación ocurre
    # únicamente en la barra de hora 00:00, se posterga a la de hora 04:00.
    stop_exit = _postpone_from_hour0(stop_breach, hour)

    # (c) Tope de tenencia: hold_bars barras después de la barra de entrada.
    cap_raw = entries.shift(hold_bars).fillna(False)
    cap_exit = _postpone_from_hour0(cap_raw, hour)

    exits = fill_exit | stop_exit | cap_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits