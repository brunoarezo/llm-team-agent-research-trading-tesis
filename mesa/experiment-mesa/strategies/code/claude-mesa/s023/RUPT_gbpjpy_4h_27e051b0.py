import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_days": (2, 6, "int"),
    "buf_bps": (2, 20, "float"),
    "hold_mult": (0.2, 1.5, "float"),
}


def indicators(df, n_days, buf_bps, hold_mult):
    bars_per_day = 6
    window = bars_per_day * int(n_days)

    high = df["high"]
    close = df["close"]

    # Nivel: maximo de los highs de las window barras PREVIAS, sin incluir la barra actual
    prior_high_max = high.shift(1).rolling(window=window, min_periods=window).max()

    buf_frac = buf_bps / 10000.0
    breakout_level = prior_high_max * (1.0 + buf_frac)
    stop_level = prior_high_max * (1.0 - buf_frac)

    hold_bars = min(round(hold_mult * bars_per_day * n_days), 30)

    out = pd.DataFrame(index=df.index)
    out["prior_high_max"] = prior_high_max
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level
    out["close"] = close
    out["hold_bars"] = hold_bars
    out["is_midnight"] = (df.index.hour == 0)

    return out


def generate_signals(df, n_days, buf_bps, hold_mult):
    ind = indicators(df, n_days, buf_bps, hold_mult)

    close = df["close"].to_numpy()
    breakout_level = ind["breakout_level"].to_numpy()
    stop_level = ind["stop_level"].to_numpy()
    is_midnight = ind["is_midnight"].to_numpy()
    hold_bars = int(ind["hold_bars"].iloc[0]) if len(ind) > 0 else 0
    hold_bars = max(hold_bars, 1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_idx = -1
    entry_stop = np.nan

    for i in range(n):
        if not np.isnan(breakout_level[i]):
            trigger = close[i] > breakout_level[i]
        else:
            trigger = False

        if not position_open:
            # No se ejecuta en barra de medianoche, y la senal no se arrastra
            if trigger and not is_midnight[i]:
                entries[i] = True
                position_open = True
                entry_idx = i
                entry_stop = stop_level[i]
        else:
            bars_since_entry = i - entry_idx
            time_exit = bars_since_entry >= hold_bars
            stop_exit = (not np.isnan(entry_stop)) and (close[i] < entry_stop)

            if time_exit or stop_exit:
                if is_midnight[i]:
                    # Regla de medianoche: posponer la salida a la barra siguiente (04:00)
                    continue
                else:
                    exits[i] = True
                    position_open = False
                    entry_idx = -1
                    entry_stop = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s