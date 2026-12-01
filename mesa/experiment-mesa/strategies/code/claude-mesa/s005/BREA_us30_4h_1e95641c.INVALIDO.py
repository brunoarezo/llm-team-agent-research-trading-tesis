import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pen_atr": (0.05, 0.6, "float"),
    "tp_atr": (1.0, 3.5, "float"),
    "stop_atr": (0.5, 2.0, "float"),
    "hold_max": (3, 24, "int"),
}


def _compute_base(df):
    hour = df.index.hour
    day = df.index.normalize()

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)

    # ATR(14) solo sobre barras de hora distinta de 00:00
    non_midnight = hour != 0
    tr_masked = tr.where(non_midnight)
    atr = tr_masked.rolling(14, min_periods=14).mean()
    atr = atr.ffill()

    # Maximo intradiario de la jornada (excluyendo la barra 00:00) usando solo
    # info ya conocida dentro del propio dia (acumulado), sin usar futuro.
    valid_high = df["high"].where(non_midnight)
    day_running_max = valid_high.groupby(day).cummax()

    # PDH de la ultima jornada CERRADA: tomamos el maximo acumulado final de
    # cada jornada (conocido solo al cierre de la ultima barra de esa jornada)
    # y lo desplazamos a la jornada siguiente mediante merge por fecha anterior.
    day_final_max = valid_high.groupby(day).max()
    day_final_max = day_final_max.sort_index()

    unique_days = day_final_max.index
    # Para cada jornada, el PDH vigente es el max de la ultima jornada
    # estrictamente anterior con datos (ya cerrada).
    pdh_by_day = pd.Series(index=unique_days, dtype=float)
    prev_val = np.nan
    for d in unique_days:
        pdh_by_day.loc[d] = prev_val
        prev_val = day_final_max.loc[d]

    pdh = day.map(pdh_by_day)

    return atr, pdh, hour, day, day_running_max


def indicators(df, pen_atr, tp_atr, stop_atr, hold_max):
    atr, pdh, hour, day, day_running_max = _compute_base(df)

    threshold = pdh + pen_atr * atr
    distance = df["close"] - threshold

    out = pd.DataFrame({
        "atr": atr,
        "pdh": pdh,
        "threshold": threshold,
        "close_minus_threshold": distance,
        "hour": hour,
    }, index=df.index)
    return out


def generate_signals(df, pen_atr, tp_atr, stop_atr, hold_max):
    atr, pdh, hour, day, day_running_max = _compute_base(df)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = atr.to_numpy()
    pdh_arr = pdh.to_numpy()
    hour_arr = hour.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    is_entry_hour = (hour_arr == 12) | (hour_arr == 16)
    valid_setup = (~np.isnan(pdh_arr)) & (~np.isnan(atr_arr))
    threshold = pdh_arr + pen_atr * atr_arr
    would_trigger = is_entry_hour & valid_setup & (close > threshold)

    day_arr = day.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    last_entry_day = None

    i = 0
    while i < n:
        if in_position:
            tp_level = entry_price + tp_atr * entry_atr
            sl_level = entry_price - stop_atr * entry_atr
            bars_held = i - entry_idx

            hit_tp = high[i] >= tp_level
            hit_sl = low[i] <= sl_level
            hit_time = bars_held >= hold_max

            if hit_tp or hit_sl or hit_time:
                if hour_arr[i] == 0:
                    # diferir la salida al cierre de la barra 04:00 siguiente
                    pass
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_price = np.nan
                    entry_atr = np.nan
        else:
            if would_trigger[i]:
                current_day = day_arr[i]
                if last_entry_day is None or current_day != last_entry_day:
                    entries[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = close[i]
                    entry_atr = atr_arr[i]
                    last_entry_day = current_day
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s