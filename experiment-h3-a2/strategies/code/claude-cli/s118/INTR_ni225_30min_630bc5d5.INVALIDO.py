import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_min": (0.1, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
    "close_pos_max": (0.15, 0.5, "float"),
}


def _session_atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def _session_markers(df):
    # Marca la primera barra de cada día (apertura de sesión) y la última
    # barra del día anterior (cierre de sesión previo), usando solo el
    # cambio de fecha del índice -- sin usar barras futuras.
    dates = pd.Series(df.index.date, index=df.index)
    is_first_of_day = dates != dates.shift(1)
    is_first_of_day.iloc[0] = True
    return is_first_of_day


def indicators(df, atr_n, gap_min, hold_bars, close_pos_max):
    atr = _session_atr(df, atr_n)
    is_open_bar = _session_markers(df)

    # c_prev: close de la ultima barra de la sesion anterior (close de la
    # barra inmediatamente anterior a la barra de apertura de hoy).
    c_prev = df["close"].shift(1).where(is_open_bar)
    c_prev = c_prev.ffill()

    # o_hoy: open de la primera barra de la sesion de hoy, propagado
    # hacia adelante solo dentro del mismo dia.
    o_hoy_raw = df["open"].where(is_open_bar)
    o_hoy = o_hoy_raw.ffill()

    # gap nocturno normalizado por ATR, calculado solo en la barra de apertura
    atr_ffill = atr.ffill()
    g = (o_hoy_raw - c_prev) / atr_ffill.replace(0, np.nan)
    g = g.where(is_open_bar)

    # minimo de la barra nocturna previa (ultima barra de la sesion anterior)
    low_prev_session_bar = df["low"].shift(1).where(is_open_bar).ffill()

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range

    out = pd.DataFrame({
        "atr": atr,
        "is_open_bar": is_open_bar.astype(float),
        "c_prev": c_prev,
        "o_hoy": o_hoy,
        "gap_norm": g,
        "low_prev_session_bar": low_prev_session_bar,
        "close_pos": close_pos,
    }, index=df.index)
    return out


def generate_signals(df, atr_n, gap_min, hold_bars, close_pos_max):
    ind = indicators(df, atr_n, gap_min, hold_bars, close_pos_max)

    is_open_bar = ind["is_open_bar"] == 1.0

    gap_bajista = ind["gap_norm"] < -gap_min
    extiende_caida = (df["close"] < df["open"]) & (df["close"] < ind["low_prev_session_bar"])
    venta_forzada = ind["close_pos"] < close_pos_max

    entries = is_open_bar & gap_bajista & extiende_caida & venta_forzada
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    dates = pd.Series(df.index.date, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_day = dates.iloc[i]
        entry_low = df["low"].iloc[i]
        o_hoy_val = ind["o_hoy"].iloc[i]
        atr_val = ind["atr"].iloc[i]
        if pd.isna(atr_val):
            continue
        stop_level = entry_low - 1.5 * atr_val

        exit_j = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if dates.iloc[j] != entry_day:
                # nunca se mantiene a traves del cierre de Tokio:
                # si cambia el dia, cerrar en la ultima barra del dia de entrada
                break
            c = df["close"].iloc[j]
            if c > o_hoy_val:
                exit_j = j
                break
            if c < stop_level:
                exit_j = j
                break
            if j == max_j:
                exit_j = j

        if exit_j is None:
            # buscar la ultima barra disponible del mismo dia de entrada
            same_day_js = [j for j in range(i + 1, n) if dates.iloc[j] == entry_day]
            if same_day_js:
                exit_j = same_day_js[-1] if same_day_js[-1] <= max_j else max_j
                exit_j = min(exit_j, max_j) if max_j >= i + 1 else same_day_js[0]
            else:
                exit_j = min(i + 1, n - 1)

        exits.iloc[exit_j] = True

    return entries, exits