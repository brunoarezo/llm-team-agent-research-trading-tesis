import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 2, "int"),          # 0=lunes, 1=martes, 2=miercoles: dia candidato de entrada
    "hora_entrada": (0, 23, "int"),        # hora (bolsa) de entrada y de referencia para la salida por tiempo
    "dias_offset_salida": (1, 4, "int"),   # dias habiles despues de dia_entrada para la salida por tiempo
    "umbral_ret": (0.0005, 0.02, "float"), # magnitud minima de debilidad acumulada desde el lunes (fraccion)
    "take_frac": (0.5, 4.0, "float"),      # multiplo de la desviacion tipica horaria para el take-profit
}


def _week_open_series(df):
    """Devuelve, para cada barra, el precio de apertura del lunes de esa misma semana
    (o el de la primera barra disponible de la semana si no hay barra de lunes).
    Solo usa informacion de la propia semana, nunca de semanas futuras."""
    iso = df.index.isocalendar()
    week_key = pd.Series((iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).values,
                          index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    monday_mask = dow == 0
    monday_open_by_week = df.loc[monday_mask, "open"].groupby(week_key[monday_mask]).first()
    first_open_by_week = df["open"].groupby(week_key).first()
    week_open_by_week = monday_open_by_week.reindex(first_open_by_week.index).fillna(first_open_by_week)

    week_open = week_key.map(week_open_by_week)
    return week_open, dow


def indicators(df, dia_entrada, hora_entrada, dias_offset_salida, umbral_ret, take_frac):
    week_open, dow = _week_open_series(df)
    hour = pd.Series(df.index.hour, index=df.index)

    # Retorno acumulado desde la apertura del lunes hasta la ultima barra CERRADA
    # anterior a la actual (shift(1) evita usar el cierre de la propia barra de decision).
    ret_since_monday = df["close"].shift(1) / week_open - 1.0

    # Volatilidad horaria reciente, usada para el take-profit dinamico.
    ret_h = df["close"].pct_change()
    std_ret_100 = ret_h.rolling(100, min_periods=20).std()

    out = pd.DataFrame(index=df.index)
    out["week_open"] = week_open
    out["dow"] = dow
    out["hour"] = hour
    out["ret_since_monday"] = ret_since_monday
    out["std_ret_100"] = std_ret_100
    return out


def generate_signals(df, dia_entrada, hora_entrada, dias_offset_salida, umbral_ret, take_frac):
    ind = indicators(df, dia_entrada, hora_entrada, dias_offset_salida, umbral_ret, take_frac)

    dia_salida = min(dia_entrada + dias_offset_salida, 4)

    entry_raw = (
        (ind["dow"] == dia_entrada)
        & (ind["hour"] == hora_entrada)
        & (ind["ret_since_monday"] < -umbral_ret)
    ).fillna(False).to_numpy()

    exit_time_raw = (
        (ind["dow"] == dia_salida)
        & (ind["hour"] == hora_entrada)
    ).to_numpy()

    close = df["close"].to_numpy(dtype=float)
    std_roll = ind["std_ret_100"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
        else:
            take_profit_hit = False
            if not math.isnan(std_roll[i]) and entry_price != 0 and not math.isnan(entry_price):
                ret_since_entry = close[i] / entry_price - 1.0
                take_profit_hit = ret_since_entry > (take_frac * std_roll[i])

            if exit_time_raw[i] or take_profit_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits