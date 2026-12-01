import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_corte": (2.0, 8.0, "float"),
    "hora_salida": (9.0, 16.0, "float"),
    "umbral_ret": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _build(df, hora_corte, hora_salida, umbral_ret, stop_atr, atr_period):
    idx = df.index
    day = idx.normalize()
    hour = idx.hour + idx.minute / 60.0

    day_series = pd.Series(day, index=idx)
    hour_series = pd.Series(hour, index=idx)

    # --- ATR causal: rolling mean del true range, solo usa barras pasadas y la actual ---
    tr = _true_range(df)
    atr = tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    # ATR "del dia previo": se fija con el ultimo valor de ATR conocido al
    # CIERRE del dia anterior y se aplica constante durante todo el dia en
    # curso. Al iniciar el dia D, el dia D-1 ya esta completo, por lo que no
    # hay fuga de informacion futura.
    atr_last_of_day = atr.groupby(day_series).last()
    atr_prev_day_by_day = atr_last_of_day.shift(1)
    atr_prev_day = day_series.map(atr_prev_day_by_day)

    # --- Ventana nocturna [0, hora_corte) UTC, solo con barras ya cerradas ---
    is_night = hour_series < hora_corte

    # Open de la primera barra del dia: se conoce desde esa misma barra en
    # adelante (es la primera barra cronologicamente del grupo), por lo que
    # usarlo en barras posteriores del mismo dia no introduce futuro.
    open_dia = df["open"].groupby(day_series).transform("first")

    # Cierre de la ultima barra nocturna conocido "hasta el momento": se
    # construye con ffill (solo mira hacia atras) dentro de cada dia, nunca
    # hacia adelante.
    night_close = df["close"].where(is_night)
    last_night_close = night_close.groupby(day_series).ffill()

    ret_noct = last_night_close / open_dia - 1.0

    # Primera barra que cierra despues de hora_corte: transicion de
    # is_night=True (barra anterior) a is_night=False (barra actual).
    is_night_prev = is_night.shift(1).fillna(False)
    entry_time_window = (~is_night) & is_night_prev

    atr_rel = atr_prev_day / open_dia
    entry_threshold = -umbral_ret * atr_rel

    entry_signal = entry_time_window & ret_noct.notna() & (ret_noct < entry_threshold)

    # Precio de entrada: el close de la barra donde se dispara la senal,
    # propagado hacia adelante (ffill, causal) dentro del mismo dia para
    # poder evaluar el stop en barras posteriores.
    entry_price_raw = df["close"].where(entry_signal)
    entry_price = entry_price_raw.groupby(day_series).ffill()

    stop_level = entry_price - stop_atr * atr_prev_day
    stop_hit = (df["low"] < stop_level) & entry_price.notna() & (~entry_signal)

    # Primera barra que cierra despues de hora_salida (misma logica causal
    # de transicion que para la entrada).
    is_after_exit_time = hour_series >= hora_salida
    is_after_exit_time_prev = is_after_exit_time.shift(1).fillna(False)
    exit_time_signal = is_after_exit_time & (~is_after_exit_time_prev)

    exit_signal = exit_time_signal | stop_hit

    out = pd.DataFrame(index=idx)
    out["hour"] = hour_series
    out["atr"] = atr
    out["atr_prev_day"] = atr_prev_day
    out["ret_noct"] = ret_noct
    out["entry_threshold"] = entry_threshold
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    out["entry_signal"] = entry_signal.fillna(False)
    out["exit_signal"] = exit_signal.fillna(False)
    return out


def indicators(df, hora_corte, hora_salida, umbral_ret, stop_atr, atr_period):
    out = _build(df, hora_corte, hora_salida, umbral_ret, stop_atr, atr_period)
    return out[
        ["hour", "atr", "atr_prev_day", "ret_noct", "entry_threshold", "entry_price", "stop_level"]
    ]


def generate_signals(df, hora_corte, hora_salida, umbral_ret, stop_atr, atr_period):
    out = _build(df, hora_corte, hora_salida, umbral_ret, stop_atr, atr_period)
    entries = out["entry_signal"].astype(bool)
    exits = out["exit_signal"].astype(bool)
    return entries, exits