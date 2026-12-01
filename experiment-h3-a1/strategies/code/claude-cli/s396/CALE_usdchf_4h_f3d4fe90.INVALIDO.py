import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_min": (0.2, 2.0, "float"),
    "ultimas_n": (10, 80, "int"),
    "hold_bars": (2, 15, "int"),
}


def _daily_closes(df):
    # Cierre diario (última barra de cada día calendario)
    daily_close = df["close"].groupby(df.index.date).last()
    daily_close.index = pd.to_datetime(daily_close.index)
    return daily_close.sort_index()


def indicators(df, caida_min, ultimas_n, hold_bars):
    daily_close = _daily_closes(df)
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(ultimas_n).std()

    weekday = pd.Series(daily_close.index.weekday, index=daily_close.index)
    is_monday = weekday == 0

    # Retorno del lunes (close lunes vs close viernes previo), solo en filas lunes
    monday_ret = daily_ret.where(is_monday)
    monday_vol = daily_vol.where(is_monday)

    # Umbral de caída: magnitud de caida supera caida_min * vol
    monday_drop_strength = (-monday_ret) / monday_vol

    # Mapear estos valores diarios (indexados por fecha del lunes) al df 4h
    daily_index = daily_close.index
    df_dates = pd.Series(pd.to_datetime(df.index.date), index=df.index)

    monday_ret_full = monday_ret.reindex(daily_index)
    monday_drop_full = monday_drop_strength.reindex(daily_index)
    monday_close_full = daily_close.where(is_monday).reindex(daily_index)
    friday_prev_close = daily_close.shift(1).where(is_monday).reindex(daily_index)

    # Propagar hacia adelante (ffill) para que martes en adelante vea el valor del lunes
    monday_ret_ffill = monday_ret_full.ffill()
    monday_drop_ffill = monday_drop_full.ffill()
    friday_prev_close_ffill = friday_prev_close.ffill()
    monday_date_of_last_monday = pd.Series(daily_index, index=daily_index).where(is_monday).ffill()

    # Mapear a timeframe 4h vía merge por fecha diaria
    map_df = pd.DataFrame({
        "monday_ret": monday_ret_ffill,
        "monday_drop_strength": monday_drop_ffill,
        "friday_prev_close": friday_prev_close_ffill,
        "monday_date": monday_date_of_last_monday,
    }, index=daily_index)

    merged = map_df.reindex(df_dates.values)
    merged.index = df.index

    out = pd.DataFrame(index=df.index)
    out["monday_return"] = merged["monday_ret"]
    out["monday_drop_strength"] = merged["monday_drop_strength"]
    out["friday_prev_close"] = merged["friday_prev_close"]
    out["weekday"] = pd.Series(df.index.weekday, index=df.index)
    out["bars_since_monday_date_change"] = np.nan  # placeholder, calculado en generate_signals

    return out


def generate_signals(df, caida_min, ultimas_n, hold_bars):
    ind = indicators(df, caida_min, ultimas_n, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    weekday = ind["weekday"].to_numpy()
    monday_ret = ind["monday_return"].to_numpy()
    monday_drop_strength = ind["monday_drop_strength"].to_numpy()
    friday_prev_close = ind["friday_prev_close"].to_numpy()
    close = df["close"].to_numpy()
    idx = df.index

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_ref_close = np.nan  # cierre viernes previo al momento de la entrada

    prev_day = None

    for i in range(n):
        day = idx[i].date()
        is_new_day_first_bar = (day != prev_day)
        prev_day = day

        if not in_position:
            # Condición de entrada: primera barra 4h del martes
            if weekday[i] == 1 and is_new_day_first_bar:
                ret = monday_ret[i]
                strength = monday_drop_strength[i]
                if (not np.isnan(ret)) and (not np.isnan(strength)):
                    if ret < 0 and strength > caida_min:
                        entries_arr[i] = True
                        in_position = True
                        entry_bar = i
                        entry_ref_close = friday_prev_close[i]
        else:
            bars_held = i - entry_bar
            reverted = (not np.isnan(entry_ref_close)) and (close[i] >= entry_ref_close)
            if bars_held >= hold_bars or reverted:
                exits_arr[i] = True
                in_position = False
                entry_bar = -1
                entry_ref_close = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits