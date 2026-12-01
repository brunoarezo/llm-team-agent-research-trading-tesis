import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "m": (0.1, 1.5, "float"),
    "dur_h": (1, 4, "int"),
    "hold_max": (2, 20, "int"),
}

# Hora UTC fija de inicio del tramo previo al solape Londres-Nueva York.
_H_INI = 11


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _reference_range(df, n):
    """Rango de referencia congelado al inicio de cada ventana horaria diaria.

    Se calcula con las n barras CERRADAS anteriores al inicio de la ventana
    (shift(1) excluye la barra en curso) y se mantiene fijo (ffill) durante
    toda la ventana, en vez de recalcularse barra a barra dentro de ella
    (lo que arrastraría el rango hacia el propio movimiento que se quiere
    detectar y anularía la señal).
    """
    hour = df.index.hour
    in_window = pd.Series((hour >= _H_INI), index=df.index) & pd.Series(
        (hour < _H_INI + 24), index=df.index
    )
    # se recalcula debajo con dur_h real; aquí solo se detecta el inicio
    return hour, in_window


def indicators(df, n, m, dur_h, hold_max):
    hour = pd.Series(df.index.hour, index=df.index)
    in_window = (hour >= _H_INI) & (hour < _H_INI + dur_h)
    was_in_window = in_window.shift(1, fill_value=False)
    window_start = in_window & (~was_in_window)

    atr = _atr(df, n)

    ref_high_raw = df["high"].rolling(n, min_periods=n).max().shift(1)
    ref_low_raw = df["low"].rolling(n, min_periods=n).min().shift(1)

    ref_high = ref_high_raw.where(window_start).ffill()
    ref_low = ref_low_raw.where(window_start).ffill()
    ref_mid = (ref_high + ref_low) / 2.0

    lower_bound = ref_low - m * atr
    bar_mid = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_high"] = ref_high
    out["ref_low"] = ref_low
    out["ref_mid"] = ref_mid
    out["lower_bound"] = lower_bound
    out["bar_mid"] = bar_mid
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, n, m, dur_h, hold_max):
    ind = indicators(df, n, m, dur_h, hold_max)

    in_window = ind["in_window"] > 0.5
    has_ref = ind["ref_low"].notna() & ind["atr"].notna()

    cond_break = df["close"] < ind["lower_bound"]
    cond_reject = df["close"] > ind["bar_mid"]

    entries = (in_window & has_ref & cond_break & cond_reject).fillna(False)

    # Salida 1: el cierre vuelve por encima de la media del rango de referencia.
    exit_reversion = (df["close"] > ind["ref_mid"]) & ind["ref_mid"].notna()

    # Salida 2: han pasado hold_max barras desde la entrada.
    exit_hold = entries.shift(hold_max, fill_value=False)

    # Salida 3: stop lógico -- el cierre cae por debajo del mínimo de la
    # barra de entrada menos 1.5*ATR. Se usa el low de la última barra de
    # entrada, propagado hacia adelante solo con datos pasados (ffill).
    entry_low = df["low"].where(entries).ffill()
    stop_line = entry_low - 1.5 * ind["atr"]
    exit_stop = (df["close"] < stop_line) & entry_low.notna()

    exits = (exit_reversion | exit_hold | exit_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits