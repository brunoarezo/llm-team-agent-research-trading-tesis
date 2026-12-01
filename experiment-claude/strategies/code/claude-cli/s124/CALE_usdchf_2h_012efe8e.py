import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "hora_salida": (0, 22, "int"),
    "dias_hold": (1, 3, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _even_hour(h):
    # Alinea el parámetro de hora a la rejilla de barras de 2h (0,2,4,...,22)
    h = int(h) % 24
    return h - (h % 2)


def indicators(df, hora_entrada, hora_salida, dias_hold, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hora_entrada_eff = _even_hour(hora_entrada)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # --- Cierre del viernes anterior, arrastrado hacia adelante (solo pasado) ---
    friday_mask = dow == 4
    friday_close = close.where(friday_mask)
    reference_close = friday_close.ffill()

    # Retorno acumulado desde ese cierre del viernes hasta la barra actual
    week_return = (close - reference_close) / reference_close

    # --- ATR de 14 barras (usa solo información pasada) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # --- Barra de entrada candidata: martes a hora_entrada con arranque de semana bajista ---
    tuesday_mask = dow == 1
    entry_hour_mask = hour == hora_entrada_eff
    entry_bar_mask = (
        tuesday_mask
        & entry_hour_mask
        & reference_close.notna()
        & (week_return < 0)
    )

    # Precio y ATR de la entrada activa, arrastrados hacia adelante hasta la siguiente entrada
    entry_price_active = close.where(entry_bar_mask).ffill()
    entry_atr_active = atr.where(entry_bar_mask).ffill()

    stop_level = entry_price_active - stop_atr * entry_atr_active

    out = pd.DataFrame(index=df.index)
    out["reference_close"] = reference_close
    out["week_return"] = week_return
    out["atr"] = atr
    out["entry_price_active"] = entry_price_active
    out["stop_level"] = stop_level
    return out


def generate_signals(df, hora_entrada, hora_salida, dias_hold, stop_atr):
    ind = indicators(df, hora_entrada, hora_salida, dias_hold, stop_atr)

    hora_entrada_eff = _even_hour(hora_entrada)
    hora_salida_eff = _even_hour(hora_salida)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    tuesday_mask = dow == 1
    entry_hour_mask = hour == hora_entrada_eff

    entries = (
        tuesday_mask
        & entry_hour_mask
        & ind["reference_close"].notna()
        & (ind["week_return"] < 0)
    )

    # Día objetivo de salida: dias_hold sesiones (días hábiles) después del martes
    exit_dow = (1 + int(dias_hold)) % 7
    exit_dow_mask = dow == exit_dow
    exit_hour_mask = hour == hora_salida_eff
    schedule_exit = exit_dow_mask & exit_hour_mask

    # Stop por ATR: la barra rompe por debajo del nivel de stop de la posición activa
    stop_exit = ind["stop_level"].notna() & (df["low"] < ind["stop_level"])

    exits = schedule_exit | stop_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits