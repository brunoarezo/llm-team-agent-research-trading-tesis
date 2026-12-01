import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_filter": (5, 60, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "dia_salida": (1, 4, "int"),
}


def indicators(df, ma_filter, atr_n, stop_atr, dia_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Filtro de tendencia: SMA sobre cierres pasados (rolling estándar, sin centrar).
    sma = close.rolling(ma_filter, min_periods=ma_filter).mean()

    # ATR causal (True Range con el cierre previo, media móvil hacia atrás).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Día de la semana de cada barra (0=lunes ... 4=viernes), a partir del propio índice.
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    prev_dow = dow.shift(1)  # solo pasado: nunca miramos la barra siguiente.

    dia_entrada = 0  # lunes, fijo segun la tesis de calendario

    # No podemos saber si "hoy" es la ultima barra del dia mirando la barra
    # siguiente (eso seria shift(-1) y usaria datos futuros). En cambio,
    # detectamos el cambio de dia usando solo el dia actual y el dia anterior
    # (shift(1), pasado). Esa deteccion solo es posible ya en la PRIMERA barra
    # del dia nuevo -> ahi es cuando, de forma causal, sabemos que la barra
    # anterior fue efectivamente la ultima del dia de entrada/salida.
    is_start_after_entry_day = (dow != prev_dow) & (prev_dow == dia_entrada)
    is_start_after_exit_day = (dow != prev_dow) & (prev_dow == dia_salida)

    # Cierre y SMA de esa "ultima barra del dia de entrada" (lunes): son datos
    # ya cerrados y disponibles (shift(1) = pasado), evaluados justo en la
    # barra donde se confirma causalmente el cambio de dia.
    entry_day_close = close.shift(1)
    entry_day_sma = sma.shift(1)

    entry_signal_raw = is_start_after_entry_day & (entry_day_close > entry_day_sma)

    # Precio de entrada propagado de forma causal: usamos el cierre de la
    # barra de entrada y lo mantenemos (groupby + 'first' dentro de cada
    # tramo entre entradas consecutivas) solo hacia adelante en el tiempo.
    trade_id = entry_signal_raw.cumsum()
    entry_price = close.where(entry_signal_raw).groupby(trade_id).transform("first")

    ret_from_entry = (close - entry_price) / entry_price
    stop_level = -stop_atr * atr / entry_price

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dow"] = dow
    out["entry_day_close"] = entry_day_close
    out["entry_day_sma"] = entry_day_sma
    out["entry_price"] = entry_price
    out["ret_from_entry"] = ret_from_entry
    out["stop_level"] = stop_level
    out["is_start_after_entry_day"] = is_start_after_entry_day.astype(float)
    out["is_start_after_exit_day"] = is_start_after_exit_day.astype(float)
    return out


def generate_signals(df, ma_filter, atr_n, stop_atr, dia_salida):
    ind = indicators(df, ma_filter, atr_n, stop_atr, dia_salida)

    entries = ind["is_start_after_entry_day"].astype(bool) & (
        ind["entry_day_close"] > ind["entry_day_sma"]
    )

    stop_triggered = ind["ret_from_entry"] < ind["stop_level"]
    stop_triggered = stop_triggered.fillna(False)

    exits = ind["is_start_after_exit_day"].astype(bool) | stop_triggered

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits