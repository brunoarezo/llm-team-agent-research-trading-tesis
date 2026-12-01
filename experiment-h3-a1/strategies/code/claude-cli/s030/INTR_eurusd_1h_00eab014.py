import pandas as pd
import numpy as np
import math

# Sesión asiática de referencia (horas UTC, dato estructural fijo, no un
# parámetro de tuning): 00:00-08:00, cerrada bastante antes de que arranque
# el solapamiento Londres-Nueva York (parametrizado por hora_inicio).
ASIA_START_HOUR = 0
ASIA_END_HOUR = 8

PARAM_SPACE = {
    "hora_inicio": (9, 15, "int"),
    "k_comp": (0.5, 1.5, "float"),
    "n_hist": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
}


def _session_aggregates(df):
    idx = df.index
    hour = idx.hour
    date = idx.normalize()

    is_asia = (hour >= ASIA_START_HOUR) & (hour < ASIA_END_HOUR)

    high_asia = df["high"].where(is_asia)
    low_asia = df["low"].where(is_asia)

    # Cummax/cummin dentro de cada día calendario: en cada barra solo usa
    # barras ya vistas de esa misma sesión asiática (causal). Fuera de la
    # sesión asiática el valor de entrada es NaN, así que se congela con un
    # ffill (también causal, solo hacia adelante) en el último valor
    # conocido de la sesión asiática ya cerrada.
    asia_high_today = high_asia.groupby(date).cummax().groupby(date).ffill()
    asia_low_today = low_asia.groupby(date).cummin().groupby(date).ffill()

    rango_asia_today = asia_high_today - asia_low_today

    # Agregado diario (una fila por día) usado EXCLUSIVAMENTE para construir
    # la media histórica de días ya cerrados (nunca del día en curso, ver
    # shift(1) más abajo).
    daily_high = df["high"].where(is_asia).groupby(date).max()
    daily_low = df["low"].where(is_asia).groupby(date).min()
    daily_rango_asia = daily_high - daily_low

    daily_close = df["close"].groupby(date).last()
    prev_day_close_daily = daily_close.shift(1)

    return asia_high_today, asia_low_today, rango_asia_today, daily_rango_asia, prev_day_close_daily, date


def indicators(df, hora_inicio, k_comp, n_hist, hold_bars):
    (
        asia_high_today,
        asia_low_today,
        rango_asia_today,
        daily_rango_asia,
        prev_day_close_daily,
        date,
    ) = _session_aggregates(df)

    # Media del rango asiático de los n_hist días ANTERIORES: rolling sobre
    # la serie diaria y luego shift(1) para excluir el propio día en curso.
    hist_mean_daily = daily_rango_asia.rolling(n_hist).mean().shift(1)

    hist_mean_asia = pd.Series(hist_mean_daily.reindex(date).to_numpy(), index=df.index)
    prev_day_close = pd.Series(prev_day_close_daily.reindex(date).to_numpy(), index=df.index)

    compresion_ratio = rango_asia_today / hist_mean_asia
    distancia_ruptura = df["close"] - asia_high_today

    out = pd.DataFrame(index=df.index)
    out["asia_high_today"] = asia_high_today
    out["asia_low_today"] = asia_low_today
    out["rango_asia_today"] = rango_asia_today
    out["hist_mean_asia"] = hist_mean_asia
    out["compresion_ratio"] = compresion_ratio
    out["prev_day_close"] = prev_day_close
    out["distancia_ruptura"] = distancia_ruptura
    return out


def generate_signals(df, hora_inicio, k_comp, n_hist, hold_bars):
    ind = indicators(df, hora_inicio, k_comp, n_hist, hold_bars)

    hour = df.index.hour
    es_barra_entrada = pd.Series(hour == hora_inicio, index=df.index)

    compresion_ok = ind["rango_asia_today"] < (k_comp * ind["hist_mean_asia"])
    ruptura_alcista = df["close"] > ind["asia_high_today"]
    momentum_diario = df["close"] > ind["prev_day_close"]

    datos_validos = (
        ind["hist_mean_asia"].notna()
        & ind["asia_high_today"].notna()
        & ind["asia_low_today"].notna()
        & ind["prev_day_close"].notna()
    )

    entries = (
        es_barra_entrada
        & compresion_ok
        & ruptura_alcista
        & momentum_diario
        & datos_validos
    ).fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada (fin del
    # solapamiento).
    salida_tiempo = entries.shift(hold_bars, fill_value=False)

    # Salida por invalidación: el cierre pierde el mínimo de la sesión
    # asiática de HOY ya cerrada (solo tiene efecto real si hay una
    # posición abierta).
    salida_invalidacion = (df["close"] < ind["asia_low_today"]).fillna(False)

    exits = (salida_tiempo | salida_invalidacion).fillna(False).astype(bool)

    return entries, exits