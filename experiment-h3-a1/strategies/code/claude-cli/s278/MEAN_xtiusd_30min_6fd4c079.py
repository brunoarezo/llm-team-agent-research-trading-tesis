import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.0, 4.0, "float"),
    "vol_pct_alto": (0.70, 0.99, "float"),
    "ma_exit": (5, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def _rolling_percentile_rank(series, window):
    """Percentil causal del último valor dentro de una ventana móvil de `window` barras
    (usa solo datos ya conocidos hasta la barra actual, inclusive)."""
    def _last_pct(x):
        return (x.values <= x.values[-1]).mean()
    return series.rolling(window=window, min_periods=window).apply(_last_pct, raw=False)


def indicators(df, atr_n, range_mult, vol_pct_alto, ma_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    atr = rng.rolling(window=atr_n, min_periods=atr_n).mean()

    span = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / span

    vol_rank = _rolling_percentile_rank(volume, 250)

    ma_exit_line = close.rolling(window=ma_exit, min_periods=ma_exit).mean()

    expansion_ratio = rng / atr

    out = pd.DataFrame(
        {
            "range": rng,
            "atr": atr,
            "expansion_ratio": expansion_ratio,
            "close_pos": close_pos,
            "vol_rank": vol_rank,
            "ma_exit_line": ma_exit_line,
            "low_no_new_low": (low >= low.shift(1)).astype(float),
        },
        index=df.index,
    )

    return out


def generate_signals(df, atr_n, range_mult, vol_pct_alto, ma_exit, hold_max):
    ind = indicators(df, atr_n, range_mult, vol_pct_alto, ma_exit, hold_max)

    low = df["low"]
    close = df["close"]

    rng = ind["range"]
    atr = ind["atr"]
    close_pos = ind["close_pos"]
    vol_rank = ind["vol_rank"]
    ma_exit_line = ind["ma_exit_line"]

    # Condición de pánico en la barra "t-2" (una barra antes de la que se evalúa, shift(1)):
    # expansión extrema de rango, cierre en el cuartil inferior y pico de actividad de tics.
    panic_range = rng.shift(1) >= (range_mult * atr.shift(1))
    panic_close = close_pos.shift(1) <= 0.25
    panic_vol = vol_rank.shift(1) >= vol_pct_alto
    panic_bar = panic_range & panic_close & panic_vol

    # Agotamiento materializado en la barra actual ("t-1"): ya no se hacen mínimos nuevos
    # respecto a la barra de pánico previa.
    exhaustion = low >= low.shift(1)

    entries_raw = panic_bar & exhaustion

    # Nivel de stop: mínimo de la barra de pánico (t-2), ya conocido en el momento de entrar.
    panic_low = low.shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    ma_exit_arr = ma_exit_line.to_numpy()
    panic_low_arr = panic_low.to_numpy()
    entries_raw_arr = entries_raw.to_numpy()

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                in_position = True
                entry_idx = i
                stop_level = panic_low_arr[i]
                entries[i] = True
        else:
            bars_held = i - entry_idx
            ma_val = ma_exit_arr[i]
            exit_now = False

            if not math.isnan(ma_val) and close_arr[i] > ma_val:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not math.isnan(stop_level) and close_arr[i] < stop_level:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s