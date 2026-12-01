import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_slot": (0, 5, "int"),      # bloque horario UTC del día: hora = entry_slot * 4 (0,4,8,12,16,20)
    "trend_n": (5, 50, "int"),        # ventana de la media móvil de tendencia del carry
    "hold_bars": (1, 20, "int"),      # barras de 4h que se mantiene la posición tras la entrada
    "stop_atr": (0.5, 4.0, "float"),  # múltiplo de ATR(14) para el stop de protección
    "dow_set": (0, 1, "int"),         # 0 = solo martes, 1 = martes y miércoles
}


def _atr14(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14).mean()


def indicators(df, entry_slot, trend_n, hold_bars, stop_atr, dow_set):
    close = df["close"]
    sma_trend = close.rolling(trend_n).mean()
    atr14 = _atr14(df)

    hour = pd.Series(df.index.hour, index=df.index)
    dayofweek = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... domingo=6

    # Condición de régimen evaluada con la barra PREVIA (sin usar la barra actual):
    # el cierre de la barra anterior por encima de su propia media móvil.
    prev_close_above_sma = (close.shift(1) > sma_trend.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr14": atr14,
            "hour": hour,
            "dayofweek": dayofweek,
            "prev_close_above_sma": prev_close_above_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_slot, trend_n, hold_bars, stop_atr, dow_set):
    ind = indicators(df, entry_slot, trend_n, hold_bars, stop_atr, dow_set)

    close = df["close"].values
    atr = ind["atr14"].values
    hour = ind["hour"].values
    dow = ind["dayofweek"].values
    trend_ok = ind["prev_close_above_sma"].values.astype(bool)

    target_hour = entry_slot * 4

    if dow_set == 0:
        allowed_days = (1,)      # solo martes
    else:
        allowed_days = (1, 2)    # martes y miércoles

    day_mask = np.isin(dow, allowed_days)
    hour_mask = hour == target_hour
    valid_data = ~np.isnan(close) & ~np.isnan(atr)

    entry_cond = day_mask & hour_mask & trend_ok & valid_data

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            price = close[i]
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = price <= stop_level
            time_exit = bars_since_entry >= hold_bars

            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s