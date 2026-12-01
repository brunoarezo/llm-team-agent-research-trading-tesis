import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 150, "int"),      # periodo de la SMA horaria de tendencia de fondo
    "crash_mult": (1.0, 4.0, "float"),  # multiplo de ATR diario que define "sigue cayendo"
    "hold_bars": (2, 30, "int"),        # barras maximas en posicion tras la entrada
    "take_mult": (0.5, 3.0, "float"),   # multiplo de ATR diario para el objetivo de beneficio
}


def _daily_context(df):
    """Construye, sin usar informacion futura, el dia calendario de cada barra,
    el retorno de precio del dia habil anterior (ya cerrado) y el ATR(14) diario
    calculado hasta el dia habil anterior, mapeados a cada barra horaria."""
    day = pd.Series(df.index.floor("D"), index=df.index)

    daily_close = df["close"].groupby(day.values).last()
    daily_high = df["high"].groupby(day.values).max()
    daily_low = df["low"].groupby(day.values).min()

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(14, min_periods=14).mean()
    ret_daily = daily_close.diff()

    # En la primera barra del dia D solo puede usarse lo cerrado hasta D-1:
    # shift(1) toma el valor de la fila anterior de la serie diaria (el dia
    # habil inmediatamente previo), nunca datos del propio dia D.
    prev_ret_aligned = ret_daily.shift(1)
    prev_atr_aligned = atr_daily.shift(1)

    hourly_prev_ret = day.map(prev_ret_aligned)
    hourly_prev_atr = day.map(prev_atr_aligned)

    return day, hourly_prev_ret, hourly_prev_atr


def indicators(df, trend_n, crash_mult, hold_bars, take_mult):
    day, prev_ret, prev_atr = _daily_context(df)

    sma_trend = df["close"].rolling(trend_n, min_periods=trend_n).mean()
    crash_threshold = -crash_mult * prev_atr
    take_distance = take_mult * prev_atr
    weekday = day.dt.dayofweek
    first_bar_of_day = (day != day.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "prev_day_return": prev_ret,
            "prev_day_atr14": prev_atr,
            "crash_threshold": crash_threshold,
            "take_distance": take_distance,
            "weekday": weekday.astype(float),
            "first_bar_of_day": first_bar_of_day,
            "hold_bars_param": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, crash_mult, hold_bars, take_mult):
    ind = indicators(df, trend_n, crash_mult, hold_bars, take_mult)

    day, prev_ret, prev_atr = _daily_context(df)
    first_bar_of_day = day != day.shift(1)
    is_tue_wed = day.dt.dayofweek.isin([1, 2])

    entries_raw = (
        first_bar_of_day
        & is_tue_wed
        & (prev_ret < 0)
        & (df["close"] > ind["sma_trend"])
        & (prev_ret > -crash_mult * prev_atr)
    )
    entries_raw = entries_raw.fillna(False).astype(bool)

    n = len(df)
    close_arr = df["close"].to_numpy()
    day_arr = day.to_numpy()
    atr_arr = prev_atr.to_numpy()
    entries_arr = entries_raw.to_numpy()

    exits = np.zeros(n, dtype=bool)
    entries_final = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_day = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            is_last_bar_of_entry_day = (i == n - 1) or (day_arr[i + 1] != entry_day)
            take_level = entry_price + take_mult * entry_atr
            hit_take = close_arr[i] > take_level
            hit_hold = bars_held >= hold_bars

            if hit_take or hit_hold or is_last_bar_of_entry_day:
                exits[i] = True
                in_position = False
                continue

        if (not in_position) and entries_arr[i] and not np.isnan(atr_arr[i]):
            in_position = True
            entries_final[i] = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            entry_day = day_arr[i]
            bars_held = 0

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits