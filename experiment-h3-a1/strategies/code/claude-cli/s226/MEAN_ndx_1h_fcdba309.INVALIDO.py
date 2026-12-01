import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_gap": (0.2, 2.0, "float"),      # umbral de hueco bajista, en múltiplos de ATR
    "n_atr": (5, 30, "int"),           # barras horarias para el ATR
    "n_trend": (10, 100, "int"),       # días para la SMA de tendencia estructural
    "hold_bars": (1, 8, "int"),        # barras horarias en posición tras la entrada
    "stop_atr": (0.5, 4.0, "float"),   # stop, en múltiplos de ATR, bajo el precio de entrada
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _first_bar_of_day(df):
    day = pd.Series(df.index.date, index=df.index)
    first_bar = day.ne(day.shift(1))
    first_bar.iloc[0] = True
    return first_bar


def _trend_sma(df, n_trend):
    # SMA sobre cierres diarios (resample), usando solo días ya completados
    # (shift(1)) para que el valor de cada día solo dependa de días anteriores.
    daily_close = df["close"].resample("1D").last().dropna()
    sma_daily = daily_close.rolling(window=n_trend, min_periods=n_trend).mean()
    sma_daily_avail = sma_daily.shift(1)
    sma_by_date = sma_daily_avail.copy()
    sma_by_date.index = sma_by_date.index.date
    day = pd.Series(df.index.date, index=df.index)
    trend_sma = day.map(sma_by_date)
    trend_sma.index = df.index
    return trend_sma.astype(float)


def indicators(df, k_gap, n_atr, n_trend, hold_bars, stop_atr):
    # hold_bars y stop_atr solo afectan a la salida (se declaran aquí por
    # coherencia de firma con generate_signals, no se usan en los indicadores).
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_prev = atr.shift(1)  # ATR conocido al cierre de la barra anterior

    prev_close = df["close"].shift(1)
    gap_atr = (prev_close - df["open"]) / atr_prev

    trend_sma = _trend_sma(df, n_trend)
    dist_to_sma = (df["close"] - trend_sma) / trend_sma

    first_bar = _first_bar_of_day(df).astype(int)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "prev_close": prev_close,
            "gap_atr": gap_atr,
            "trend_sma": trend_sma,
            "dist_to_sma": dist_to_sma,
            "first_bar": first_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_gap, n_atr, n_trend, hold_bars, stop_atr):
    ind = indicators(df, k_gap, n_atr, n_trend, hold_bars, stop_atr)

    first_bar = ind["first_bar"].astype(bool)
    gap_down = ind["gap_atr"] > k_gap                 # hueco bajista significativo
    trend_ok = df["close"] > ind["trend_sma"]          # tendencia estructural alcista

    raw_entries = (first_bar & gap_down & trend_ok).fillna(False).astype(bool)

    n = len(df)
    close_arr = df["close"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    entries_arr = raw_entries.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = (not np.isnan(stop_level)) and close_arr[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i] and not np.isnan(atr_arr[i]):
            final_entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]

    entries = pd.Series(final_entries, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits