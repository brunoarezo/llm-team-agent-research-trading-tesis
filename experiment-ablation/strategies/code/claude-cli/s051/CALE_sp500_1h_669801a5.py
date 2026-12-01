import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (3, 20, "int"),
    "p": (0.5, 4.0, "float"),
    "s": (0.5, 5.0, "float"),
    "atr_period": (10, 40, "int"),
    "first_n_days": (1, 6, "int"),
}

# Ventana de "cierre de mes": últimos N días naturales del mes (constante estructural,
# no libre: define la parte final de la ventana de turno de mes; la parte inicial
# la controla el parámetro libre first_n_days).
_LAST_N_CALENDAR_DAYS = 3


def _month_calendar_features(df):
    """Features de calendario, 100% causales: dependen solo de la fecha de la
    propia barra (día del mes y días que tiene ese mes, ambos conocidos de
    antemano) y de un conteo hacia adelante dentro del mes (cumcount, que solo
    usa filas ya vistas). Nunca dependen de filas futuras del DataFrame."""
    idx = df.index
    day = idx.day.astype(float)
    days_in_month = idx.days_in_month.astype(float)
    month_key = idx.year * 100 + idx.month

    trading_day_of_month = (
        pd.Series(1, index=df.index).groupby(month_key).cumcount() + 1
    ).astype(float)

    days_from_month_end = pd.Series(days_in_month - day, index=df.index)

    return trading_day_of_month, days_from_month_end


def indicators(df, m, p, s, atr_period, first_n_days):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil corta para detectar retrocesos dentro de la ventana de flujo.
    sma_m = close.rolling(window=m, min_periods=m).mean()

    # ATR(atr_period) causal (usa solo cierres pasados vía shift(1)).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    trading_day_of_month, days_from_month_end = _month_calendar_features(df)

    in_window = (
        (days_from_month_end < _LAST_N_CALENDAR_DAYS)
        | (trading_day_of_month <= first_n_days)
    ).astype(float)

    tp_distance = p * atr
    sl_distance = s * atr

    out = pd.DataFrame(
        {
            "sma_m": sma_m,
            "atr": atr,
            "trading_day_of_month": trading_day_of_month,
            "days_from_month_end": days_from_month_end,
            "in_window": in_window,
            "tp_distance": tp_distance,
            "sl_distance": sl_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, p, s, atr_period, first_n_days):
    ind = indicators(df, m, p, s, atr_period, first_n_days)

    close = df["close"].values
    volume = df["volume"].values
    sma_m = ind["sma_m"].values
    atr = ind["atr"].values
    in_window = ind["in_window"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            # Entrar largo dentro de la ventana de turno de mes, comprando el
            # retroceso bajo la media corta; se exige volumen>0 para evitar
            # barras de libro vacío fuera de la sesión de contado.
            if (
                in_window[i]
                and not math.isnan(sma_m[i])
                and not math.isnan(atr[i])
                and volume[i] > 0
                and close[i] < sma_m[i]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
        else:
            exit_now = False
            # Salida forzada: la ventana de turno de mes se cerró.
            if not in_window[i]:
                exit_now = True
            elif not math.isnan(entry_atr) and entry_atr > 0:
                # Toma de beneficio: p * ATR(20) sobre el precio de entrada.
                if close[i] - entry_price >= p * entry_atr:
                    exit_now = True
                # Stop: s * ATR(20) en contra desde el precio de entrada.
                elif entry_price - close[i] >= s * entry_atr:
                    exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits