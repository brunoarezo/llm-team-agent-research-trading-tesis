import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),       # 0=lunes ... 4=viernes
    "ret_umbral": (-0.03, 0.03, "float"),
    "rango_max": (1.0, 5.0, "float"),
    "hold_bars": (4, 24, "int"),
    "stop_pct": (0.3, 3.0, "float"),
}


def _daily_stats(df):
    """Agrega estadisticos diarios (OHLC completos, ya cerrados) a partir de
    las barras horarias. No usa informacion futura: cada fila del resultado
    diario solo depende de barras de ese mismo dia."""
    day_key = df.index.floor("D")
    daily_high = df["high"].groupby(day_key).max()
    daily_low = df["low"].groupby(day_key).min()
    daily_close = df["close"].groupby(day_key).last()
    daily_high.index = pd.to_datetime(daily_high.index)
    daily_low.index = pd.to_datetime(daily_low.index)
    daily_close.index = pd.to_datetime(daily_close.index)
    daily_range = daily_high - daily_low
    daily_return = daily_close.pct_change()
    return day_key, daily_return, daily_range


def indicators(df, dia_semana, ret_umbral, rango_max, hold_bars, stop_pct):
    day_key, daily_return, daily_range = _daily_stats(df)

    median_range_20 = daily_range.rolling(20, min_periods=20).median()

    # Desplazamos un dia: el valor disponible al abrir el dia D es el del dia
    # D-1 (ya cerrado por completo antes de la apertura de D).
    prev_return = daily_return.shift(1)
    prev_range = daily_range.shift(1)
    prev_median_range = median_range_20.shift(1)

    prev_return_bar = prev_return.reindex(day_key).values
    prev_range_bar = prev_range.reindex(day_key).values
    prev_median_bar = prev_median_range.reindex(day_key).values

    range_ratio = prev_range_bar / prev_median_bar

    out = pd.DataFrame(
        {
            "prev_day_return": prev_return_bar,
            "prev_day_range": prev_range_bar,
            "median_range_20": prev_median_bar,
            "range_ratio": range_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_semana, ret_umbral, rango_max, hold_bars, stop_pct):
    n = len(df)
    ind = indicators(df, dia_semana, ret_umbral, rango_max, hold_bars, stop_pct)

    day_key = df.index.floor("D")
    is_first_bar_of_day = day_key != pd.Series(day_key).shift(1).values

    weekday_match = df.index.dayofweek == dia_semana

    cond_return = ind["prev_day_return"] < ret_umbral
    cond_range = ind["prev_day_range"] <= rango_max * ind["median_range_20"]

    raw_entries = (
        is_first_bar_of_day
        & weekday_match
        & cond_return.values
        & cond_range.values
    )
    raw_entries = pd.Series(raw_entries, index=df.index).fillna(False).astype(bool)

    entries = raw_entries.copy()
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()

    entry_positions = np.where(entries.to_numpy())[0]

    for i in entry_positions:
        entry_price = open_arr[i]
        stop_price = entry_price * (1.0 - stop_pct / 100.0)
        target_exit = min(i + int(hold_bars), n - 1)

        exit_pos = target_exit
        for j in range(i + 1, target_exit + 1):
            if low_arr[j] <= stop_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits