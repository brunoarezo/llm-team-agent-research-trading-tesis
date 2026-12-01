import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_objetivo": (3, 4, "int"),
    "ultimas_n": (2, 8, "int"),
    "umbral_debilidad": (0.0, 0.015, "float"),
    "vol_window": (20, 150, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, dia_objetivo, ultimas_n, umbral_debilidad, vol_window, hold_bars):
    close = df["close"]

    # Retorno acumulado de las ultimas_n barras CERRADAS (usa solo pasado)
    ret_acum = close / close.shift(ultimas_n) - 1.0

    # Volatilidad rodante de retornos de 1 barra
    ret_1 = close.pct_change()
    vol_std = ret_1.rolling(window=vol_window, min_periods=vol_window).std()

    # Percentil 80 rodante de esa volatilidad (ventana hacia atrás, sin centrar)
    vol_p80 = vol_std.rolling(window=vol_window, min_periods=vol_window).quantile(0.8)

    # Estructura calendario: día de la semana y hora de cada barra (determinista,
    # no depende de precios futuros; es la grilla fija de sesión del instrumento)
    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    # Hora de la última barra de la sesión diaria: propiedad fija de la grilla
    # horaria del instrumento, no un dato de precio futuro.
    session_last_hour = int(hour.max()) if len(hour) > 0 else 0

    is_target_day = (weekday == dia_objetivo).astype(float)
    is_last_bar_of_session = (hour == session_last_hour).astype(float)

    weak_return = (ret_acum < -umbral_debilidad).astype(float)
    calm_vol = (vol_std <= vol_p80).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["vol_std"] = vol_std
    out["vol_p80"] = vol_p80
    out["weekday"] = weekday
    out["hour"] = hour
    out["is_target_day"] = is_target_day
    out["is_last_bar_of_session"] = is_last_bar_of_session
    out["weak_return"] = weak_return
    out["calm_vol"] = calm_vol
    return out


def generate_signals(df, dia_objetivo, ultimas_n, umbral_debilidad, vol_window, hold_bars):
    close = df["close"]
    ind = indicators(df, dia_objetivo, ultimas_n, umbral_debilidad, vol_window, hold_bars)

    trigger = (
        (ind["is_target_day"] > 0.5)
        & (ind["is_last_bar_of_session"] > 0.5)
        & (ind["weak_return"] > 0.5)
        & (ind["calm_vol"] > 0.5)
        & ind["ret_acum"].notna()
        & ind["vol_std"].notna()
        & ind["vol_p80"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Salida fija al horizonte take_pct (objetivo de beneficio dentro del
    # horizonte de hold_bars barras, sin exceder varias veces los costes)
    take_pct = 0.01

    in_position = False
    entry_price = None
    bars_since_entry = 0

    close_vals = close.values
    trigger_vals = trigger.values

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            current_ret = close_vals[i] / entry_price - 1.0
            if bars_since_entry >= hold_bars or current_ret >= take_pct:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                bars_since_entry = 0
            continue

        if trigger_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_vals[i]
            bars_since_entry = 0

    return entries, exits