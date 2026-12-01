import pandas as pd
import numpy as np
from datetime import time as _time

PARAM_SPACE = {
    "pos_min": (0.50, 0.90, "float"),     # umbral de posicion del cierre dentro del rango de la 1a barra
    "gap_max": (0.0, 1.5, "float"),       # gap maximo (en multiplos de ATR) para considerar "no descontado"
    "atr_period": (5, 40, "int"),         # periodo del ATR de 30min usado para normalizar el gap
}

# Hora de apertura de la ultima barra RTH de 30min del Nasdaq (sesion 9:30-16:00,
# se asume que el indice etiqueta el INICIO de cada barra: la ultima barra abre a las 15:30).
_LAST_BAR_OPEN_TIME = _time(15, 30)


def _session_date(df):
    # Fecha de sesion de cada barra (solo usa el propio timestamp de la barra).
    return pd.Series(df.index.date, index=df.index)


def indicators(df, pos_min, gap_max, atr_period):
    day = _session_date(df)

    # --- primera barra de cada sesion (comparacion hacia atras, no futura) ---
    is_first_bar = day.ne(day.shift(1))

    # --- posicion del cierre dentro del rango de la propia barra ---
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    pos_in_range = (df["close"] - df["low"]) / rng

    # --- ATR de 30min (True Range clasico, solo con datos pasados/actuales de la barra) ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR conocido ANTES de que abra la barra actual (excluye el rango de la barra en curso).
    atr_prev = atr.shift(1)

    # --- cierre de la sesion americana anterior, propagado sin mirar al futuro ---
    daily_close = df["close"].groupby(day).last()      # un valor por dia, con datos de ese mismo dia (ya cerrado)
    prev_day_close_daily = daily_close.shift(1)         # cierre del dia anterior (solo pasado)
    prev_day_close = day.map(prev_day_close_daily)

    # --- gap de apertura respecto al cierre de la sesion anterior ---
    gap = df["open"] - prev_day_close
    gap_norm = gap / atr_prev  # gap medido en multiplos de ATR

    # --- minimo de la primera barra de la sesion, propagado hacia adelante con datos ya conocidos ---
    first_bar_low_raw = df["low"].where(is_first_bar)
    first_bar_low = first_bar_low_raw.ffill()  # solo usa el ultimo valor conocido (pasado), nunca futuro

    # --- ultima barra de la sesion, detectada por su propio timestamp (constante de mercado conocida
    #     de antemano, no calculada mirando filas futuras del mismo dia) ---
    is_last_bar = pd.Series(df.index.time == _LAST_BAR_OPEN_TIME, index=df.index)

    out = pd.DataFrame(
        {
            "pos_in_range": pos_in_range,
            "atr": atr,
            "atr_prev": atr_prev,
            "gap": gap,
            "gap_norm": gap_norm,
            "gap_threshold": pd.Series(gap_max, index=df.index),
            "prev_day_close": prev_day_close,
            "first_bar_low": first_bar_low,
            "is_first_bar": is_first_bar.astype(int),
            "is_last_bar": is_last_bar.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_min, gap_max, atr_period):
    ind = indicators(df, pos_min, gap_max, atr_period)

    is_first_bar = ind["is_first_bar"].astype(bool)
    is_last_bar = ind["is_last_bar"].astype(bool)

    # Condicion (a): cierre de la 1a barra en su tercio superior propio
    strong_close = ind["pos_in_range"] > pos_min

    # Condicion (b): gap plano o bajista, no descontado (menor que gap_max * ATR)
    flat_or_down_gap = ind["gap_norm"] < gap_max

    entries = is_first_bar & strong_close & flat_or_down_gap
    entries = entries.fillna(False)

    # Salida: cierre de la ultima barra de la sesion, o stop si el cierre perfora
    # el minimo de la primera barra de esa misma sesion.
    stop_hit = df["close"] < ind["first_bar_low"]
    exits = (is_last_bar | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits