import numpy as np
import pandas as pd

PARAM_SPACE = {
    "caida_max": (0.002, 0.03, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _prev_day_return_and_flag(df):
    """Calcula, de forma causal:
    - is_first_bar_of_day: True en la primera barra de cada fecha de calendario
      (detectado comparando con la fecha de la barra ANTERIOR via shift(1),
      nunca con la siguiente).
    - prev_day_return: retorno de la jornada de calendario inmediatamente
      anterior a la fecha de la barra actual, calculado como
      (cierre_ultimo(D-1) - cierre_ultimo(D-2)) / cierre_ultimo(D-2).
      Este valor solo depende de dos jornadas ya completamente cerradas antes
      de que empiece la jornada D, así que está disponible desde la primera
      barra de D sin mirar al futuro.
    """
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    is_first_bar_of_day = (dates != prev_dates) & prev_dates.notna()
    if len(is_first_bar_of_day) > 0:
        is_first_bar_of_day.iloc[0] = False

    # Cierre de la ultima barra observada de cada fecha de calendario.
    daily_close = df["close"].groupby(dates).last()
    daily_close_prev1 = daily_close.shift(1)
    daily_close_prev2 = daily_close.shift(2)
    daily_ret_prev = (daily_close_prev1 - daily_close_prev2) / daily_close_prev2

    prev_day_return = dates.map(daily_ret_prev)
    prev_day_return.index = df.index

    return is_first_bar_of_day, prev_day_return


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, caida_max, hold_bars, stop_atr, atr_n):
    is_first_bar_of_day, prev_day_return = _prev_day_return_and_flag(df)
    atr = _atr(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(int)
    out["prev_day_return"] = prev_day_return
    out["atr"] = atr
    # Umbral de retroceso moderado usado en la entrada, expuesto como
    # referencia continua (no depende del futuro, es un parametro fijo).
    out["caida_max_umbral"] = -float(caida_max)
    return out


def generate_signals(df, caida_max, hold_bars, stop_atr, atr_n):
    is_first_bar_of_day, prev_day_return = _prev_day_return_and_flag(df)
    atr = _atr(df, atr_n)

    candidate_entry = (
        is_first_bar_of_day
        & prev_day_return.notna()
        & (prev_day_return < 0.0)
        & (prev_day_return > -caida_max)
    )
    candidate_entry = candidate_entry.fillna(False)

    n = len(df)
    low = df["low"].to_numpy()
    atr_arr = atr.to_numpy()
    cand_arr = candidate_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    entry_atr = np.nan
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_since = i - entry_idx
            stop_level = entry_low - stop_atr * entry_atr
            stop_hit = (not np.isnan(stop_level)) and (low[i] < stop_level)
            time_hit = bars_since >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and cand_arr[i]:
            in_position = True
            entry_idx = i
            entry_low = low[i]
            entry_atr = atr_arr[i]
            entries_arr[i] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits