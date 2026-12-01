import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.002, 0.03, "float"),   # caída acumulada del jueves exigida (0.2%-3%)
    "pct_cierre": (0.05, 0.6, "float"),     # percentil inferior del rango intradía del jueves
    "hold_bars": (1, 24, "int"),            # barras de 1h que se mantiene la posición
    "stop_atr": (0.5, 4.0, "float"),        # múltiplos de ATR(20) para el stop de salida
}


def indicators(df, umbral_ret, pct_cierre, hold_bars, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    fecha = pd.Series(df.index.date, index=df.index)

    is_thursday = dow == 3
    is_friday = dow == 4

    # Última barra de 1h antes del cierre diario del feed: se asume reticula
    # horaria 0-23h, por lo que hour == 23 identifica esa barra usando solo
    # información de la propia fila (causal, sin mirar barras futuras).
    is_last_bar_thu = is_thursday & (hour == 23)
    is_last_bar_fri = is_friday & (hour == 23)

    # Apertura de la primera barra del día: siempre un valor ya conocido
    # (barra 0 del mismo día), nunca de una barra posterior.
    open_first_of_day = open_.groupby(fecha).transform("first")
    ret_acum_dia = (close - open_first_of_day) / open_first_of_day

    # Rango alto-bajo acumulado DENTRO del día hasta la barra actual
    # (cummax/cummin por grupo: solo usa barras ya cerradas del mismo día).
    high_acum = high.groupby(fecha).cummax()
    low_acum = low.groupby(fecha).cummin()
    rango = (high_acum - low_acum).replace(0.0, np.nan)
    close_pos_rango = (close - low_acum) / rango
    close_pos_rango = close_pos_rango.fillna(1.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_acum_dia"] = ret_acum_dia
    out["close_pos_rango"] = close_pos_rango
    out["atr20"] = atr20
    out["is_last_bar_thu"] = is_last_bar_thu
    out["is_last_bar_fri"] = is_last_bar_fri
    return out


def generate_signals(df, umbral_ret, pct_cierre, hold_bars, stop_atr):
    ind = indicators(df, umbral_ret, pct_cierre, hold_bars, stop_atr)

    entry_cond = (
        ind["is_last_bar_thu"]
        & (ind["ret_acum_dia"] < -umbral_ret)
        & (ind["close_pos_rango"] <= pct_cierre)
        & ind["atr20"].notna()
    )

    n = len(df)
    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = ind["atr20"].to_numpy()
    entry_cond_vals = entry_cond.to_numpy()
    is_last_bar_fri = ind["is_last_bar_fri"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            stop_price = entry_price - stop_atr * entry_atr
            hit_stop = low_vals[i] <= stop_price
            hit_hold = bars_in_pos >= hold_bars
            hit_forced = bool(is_last_bar_fri[i])

            if hit_stop or hit_hold or hit_forced:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
        else:
            if entry_cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits