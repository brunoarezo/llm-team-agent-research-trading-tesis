import pandas as pd
import numpy as np

# Periodo fijo (en barras de 4h) para el ATR. No es un parámetro libre porque
# no representa una hipótesis a optimizar, sino una escala de volatilidad
# estándar usada como vara de medir para el objetivo y el stop.
ATR_PERIOD = 14

PARAM_SPACE = {
    "n_weeks": (4, 20, "int"),      # ventana de semanas para la std de retornos semanales
    "k_max": (1.0, 4.0, "float"),   # múltiplo máximo de std: excluye semanas de crash
    "hold_bars": (6, 40, "int"),    # barras de 4h en cartera (~2-4 días de trading)
    "k_obj": (1.0, 5.0, "float"),   # objetivo de beneficio en múltiplos de ATR
    "k_stop": (1.0, 5.0, "float"),  # stop de pérdida en múltiplos de ATR
}


def indicators(df, n_weeks, k_max, hold_bars, k_obj, k_stop):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # ATR clásico (Wilder simplificado con media móvil simple), solo con
    # información hasta la barra actual.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    # Identificador de semana de trading (lunes-domingo) para cada barra.
    week_period = df.index.to_period("W")
    week_period_series = pd.Series(week_period, index=df.index)

    # Cierre semanal = último cierre disponible dentro de cada semana
    # (viernes). Se calcula por semana, sin usar barras de semanas futuras.
    weekly_close = close.groupby(week_period).last()
    weekly_ret = weekly_close.pct_change()
    weekly_std = weekly_ret.rolling(n_weeks, min_periods=n_weeks).std()

    # Desplazamos una semana: para cualquier barra de la semana t, el dato
    # "previo" disponible es el retorno/std calculado hasta la semana t-1,
    # que ya está totalmente cerrado cuando arranca la semana t.
    prev_week_ret_by_week = weekly_ret.shift(1)
    prev_week_std_by_week = weekly_std.shift(1)

    prev_week_ret = week_period_series.map(prev_week_ret_by_week)
    prev_week_std = week_period_series.map(prev_week_std_by_week)

    # Primera barra de cada semana (arranque semanal).
    is_new_week = (week_period_series != week_period_series.shift(1)).astype(float)

    abs_ratio = prev_week_ret.abs() / prev_week_std

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_week_ret": prev_week_ret,
            "prev_week_std": prev_week_std,
            "is_new_week": is_new_week,
            "abs_ratio": abs_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_weeks, k_max, hold_bars, k_obj, k_stop):
    ind = indicators(df, n_weeks, k_max, hold_bars, k_obj, k_stop)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    is_new_week = ind["is_new_week"].to_numpy()
    prev_ret = ind["prev_week_ret"].to_numpy()
    prev_std = ind["prev_week_std"].to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close[i]
            hit_target = price >= entry_price + k_obj * entry_atr
            hit_stop = price <= entry_price - k_stop * entry_atr
            time_exit = bars_in_trade >= hold_bars
            if hit_target or hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if is_new_week[i] == 1.0 and not np.isnan(prev_ret[i]) and not np.isnan(prev_std[i]) and not np.isnan(atr[i]) and prev_std[i] > 0:
                cond_negative = prev_ret[i] < 0.0
                cond_magnitude = abs(prev_ret[i]) <= k_max * prev_std[i]
                if cond_negative and cond_magnitude:
                    entries_arr[i] = True
                    in_position = True
                    entry_price = close[i]
                    entry_atr = atr[i]
                    bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits