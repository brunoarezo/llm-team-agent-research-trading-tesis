import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 14, "int"),
    "trend_n": (20, 120, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_mult": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, hora_entrada, trend_n, hold_bars, stop_mult, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    hour_of_bar = df.index.hour
    is_entry_hour = pd.Series(hour_of_bar == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["is_entry_hour"] = is_entry_hour
    out["close_above_ma"] = close > trend_ma
    return out


def generate_signals(df, hora_entrada, trend_n, hold_bars, stop_mult, atr_n):
    ind = indicators(df, hora_entrada, trend_n, hold_bars, stop_mult, atr_n)
    close = df["close"]

    raw_signal = ind["is_entry_hour"] & ind["close_above_ma"]
    # La entrada se ejecuta en la apertura de la barra siguiente:
    # la señal booleana se marca en la barra actual (la del cierre que
    # confirma la condición) y el motor de backtest asume ejecución
    # en el open siguiente; aquí simplemente evitamos usar datos futuros.
    entries = raw_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_close = np.full(n, np.nan)
    entry_atr = np.full(n, np.nan)
    bars_since_entry = np.full(n, np.nan)

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entries_vals = entries.to_numpy()

    in_position = False
    bars_held = 0
    ref_close = np.nan
    ref_atr = np.nan

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = ref_close - stop_mult * ref_atr
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_vals[i] = True
                in_position = False

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_held = 0
            ref_close = close_vals[i]
            ref_atr = atr_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits