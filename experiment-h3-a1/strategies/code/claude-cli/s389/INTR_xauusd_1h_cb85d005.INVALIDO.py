import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "vol_mult": (1.05, 2.5, "float"),
    "ma_len": (5, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "lookback_days": (10, 40, "int"),
}


def _day_id(df):
    idx = df.index
    return idx.normalize()


def indicators(df, hora_entrada, vol_mult, ma_len, hold_bars, lookback_days):
    close = df["close"]
    volume = df["volume"]
    hours = df.index.hour
    day = _day_id(df)

    day_df = pd.DataFrame({"day": day, "hour": hours, "volume": volume.values}, index=df.index)

    # Volumen acumulado dentro del día, hasta e incluyendo la barra actual
    cum_vol_day = day_df.groupby("day")["volume"].cumsum()

    # Volumen acumulado del día en la barra de hora_entrada (valor fijado al final del día que
    # corresponda a esa hora). Se propaga hacia adelante dentro del mismo día para que las barras
    # posteriores a hora_entrada del mismo día conozcan ese valor sin usar información futura
    # (la barra de hora_entrada ya está cerrada en ese punto).
    mask_entry_hour = day_df["hour"] == hora_entrada
    cum_vol_at_entry_hour = cum_vol_day.where(mask_entry_hour)
    cum_vol_at_entry_hour = cum_vol_at_entry_hour.groupby(day).ffill()

    # Media histórica de ese acumulado-a-hora_entrada en los últimos lookback_days días hábiles
    # distintos (una observación por día), usando solo días previos (shift(1) sobre la serie diaria).
    daily_val = cum_vol_at_entry_hour.groupby(day).last()
    daily_val_mean = daily_val.shift(1).rolling(lookback_days, min_periods=max(5, lookback_days // 2)).mean()
    # Mapear la media (calculada con días anteriores) de vuelta a cada barra de su día
    avg_cum_vol_prev_days = day.map(daily_val_mean)

    vol_ratio = cum_vol_at_entry_hour / avg_cum_vol_prev_days

    # Cierre de la primera barra del día (conocido ya en la propia primera barra)
    first_close_day = close.groupby(day).transform("first")

    # Cierre de la barra de hora_entrada, propagado hacia adelante dentro del día
    close_at_entry_hour = close.where(mask_entry_hour)
    close_at_entry_hour = close_at_entry_hour.groupby(day).ffill()

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    ind = pd.DataFrame(index=df.index)
    ind["cum_vol_day"] = cum_vol_day
    ind["cum_vol_at_entry_hour"] = cum_vol_at_entry_hour
    ind["avg_cum_vol_prev_days"] = avg_cum_vol_prev_days
    ind["vol_ratio"] = vol_ratio
    ind["first_close_day"] = first_close_day
    ind["close_at_entry_hour"] = close_at_entry_hour
    ind["ma"] = ma
    ind["hour"] = hours
    return ind


def generate_signals(df, hora_entrada, vol_mult, ma_len, hold_bars, lookback_days):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, hora_entrada, vol_mult, ma_len, hold_bars, lookback_days)

    hours = df.index.hour
    day = _day_id(df)
    n = len(df)

    is_entry_hour = hours == hora_entrada

    cond_vol = ind["vol_ratio"] > vol_mult
    cond_dir = ind["close_at_entry_hour"] > ind["first_close_day"]
    cond_ma = ind["close_at_entry_hour"] > ind["ma"]

    signal_on_entry_bar = is_entry_hour & cond_vol & cond_dir & cond_ma

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pos_arr = np.full(n, False)
    entry_idx = np.where(signal_on_entry_bar.values)[0]
    low_vals = low.values
    close_vals = close.values
    day_vals = day.values

    busy_until = -1  # índice hasta el cual (inclusive) ya hay una operación abierta

    for i in entry_idx:
        entry_bar = i + 1
        if entry_bar >= n:
            continue
        if entry_bar <= busy_until:
            continue
        if day_vals[entry_bar] != day_vals[i]:
            # la barra siguiente ya pertenece a otro día (poco probable con datos 1h intradía)
            continue

        entries.iloc[entry_bar] = True
        stop_level = low_vals[i]

        exit_bar = min(entry_bar + hold_bars, n - 1)
        hit_stop_bar = None
        for j in range(entry_bar, exit_bar + 1):
            if close_vals[j] < stop_level:
                hit_stop_bar = j
                break

        final_exit_bar = hit_stop_bar if hit_stop_bar is not None else exit_bar
        exits.iloc[final_exit_bar] = True
        busy_until = final_exit_bar

    return entries, exits