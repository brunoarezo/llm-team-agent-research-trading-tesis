import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 2, "int"),      # 0=lunes, 1=martes, 2=miercoles
    "hora_entrada": (0, 20, "int"),    # hora (UTC/broker) de apertura de la barra 4h
    "ma_filtro": (10, 60, "int"),      # periodo de la media de tendencia
    "hold_bars": (2, 15, "int"),       # barras de 4h que se mantiene la posicion
    "stop_atr": (0.5, 4.0, "float"),   # multiplicador de ATR14 para el stop
}


def indicators(df, dia_entrada, hora_entrada, ma_filtro, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media de tendencia (solo con barras cerradas: rolling no usa datos futuros)
    ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    # ATR de 14 barras (true range clasico), calculado hacia atras
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma
    out["atr14"] = atr14
    out["dayofweek"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, dia_entrada, hora_entrada, ma_filtro, hold_bars, stop_atr):
    ind = indicators(df, dia_entrada, hora_entrada, ma_filtro, hold_bars, stop_atr)

    close = df["close"]
    ma = ind["ma_filtro"]
    atr14 = ind["atr14"]
    dow = ind["dayofweek"]
    hour = ind["hour"]

    trend_ok = close > ma
    day_ok = dow == dia_entrada
    hour_ok = hour >= hora_entrada
    cond = trend_ok & day_ok & hour_ok & ma.notna() & atr14.notna()

    # Identifica la primera barra de la semana que cumple la condicion
    # (entrada semanal fija), usando solo informacion hasta la barra actual.
    iso = df.index.isocalendar()
    week_key = pd.Series(
        iso["year"].astype(str).values + "-" + iso["week"].astype(str).values,
        index=df.index,
    )
    first_in_week = cond & (cond.groupby(week_key).cumsum() == 1)

    close_vals = close.to_numpy()
    atr_vals = atr14.to_numpy()
    first_vals = first_in_week.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            exit_now = (close_vals[i] < stop_level) or (bars_held >= hold_bars)
            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if first_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits