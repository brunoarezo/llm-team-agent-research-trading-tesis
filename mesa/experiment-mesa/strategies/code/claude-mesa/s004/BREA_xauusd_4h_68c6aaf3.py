import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "level_n": (4, 30, "int"),
    "quiet_mult": (0.5, 1.3, "float"),
    "exp_mult": (2.0, 4.5, "float"),
    "hold_max": (40, 220, "int"),
}


def indicators(df, level_n, quiet_mult, exp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    median_range_50 = rng.rolling(50, min_periods=50).median()
    median_volume_50 = volume.rolling(50, min_periods=50).median()

    # Nivel: maximo de los cierres de las level_n barras PREVIAS a cada barra
    # (no incluye la barra actual -> sin look-ahead).
    level_raw = close.shift(1).rolling(level_n, min_periods=level_n).max()

    # Ruptura en la propia barra: su cierre supera ese nivel.
    breakout = close > level_raw
    breakout_level = level_raw.where(breakout)

    # El nivel queda "congelado" en el valor de la ultima ruptura ocurrida
    # dentro de las 8 barras anteriores a la barra actual.
    frozen_level = breakout_level.shift(1).ffill(limit=8)

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["median_range_50"] = median_range_50
    out["median_volume_50"] = median_volume_50
    out["level_raw"] = level_raw
    out["breakout"] = breakout.astype(float)
    out["frozen_level"] = frozen_level
    out["midpoint"] = midpoint
    out["quiet_threshold"] = quiet_mult * median_range_50
    out["expansion_threshold"] = exp_mult * median_range_50
    return out


def generate_signals(df, level_n, quiet_mult, exp_mult, hold_max):
    ind = indicators(df, level_n, quiet_mult, exp_mult, hold_max)

    n = len(df)
    hour = df.index.hour

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    volume = df["volume"].to_numpy()

    frozen_level = ind["frozen_level"].to_numpy()
    rng = ind["range"].to_numpy()
    median_range_50 = ind["median_range_50"].to_numpy()
    median_volume_50 = ind["median_volume_50"].to_numpy()
    midpoint = ind["midpoint"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_price = np.nan
    deferred_exit = False

    for t in range(n):
        # Salida diferida: si en la barra anterior correspondia cerrar pero
        # era la de las 00:00, se cierra ahora al cierre de esta barra.
        if in_position and deferred_exit:
            exits[t] = True
            in_position = False
            deferred_exit = False
            continue

        if not in_position:
            if hour[t] != 0 and not np.isnan(frozen_level[t]) and not np.isnan(
                median_range_50[t]
            ) and not np.isnan(median_volume_50[t]):
                cond_sobre_nivel = close[t] > frozen_level[t]
                cond_muda = rng[t] <= quiet_mult * median_range_50[t]
                cond_vacia = volume[t] < median_volume_50[t]
                cond_fuerte = close[t] >= midpoint[t]

                if cond_sobre_nivel and cond_muda and cond_vacia and cond_fuerte:
                    entries[t] = True
                    in_position = True
                    entry_idx = t
                    entry_low = low[t]
                    entry_price = close[t]
        else:
            bars_held = t - entry_idx
            stop_hit = close[t] < entry_low
            target_hit = (
                not np.isnan(median_range_50[t])
                and rng[t] >= exp_mult * median_range_50[t]
                and close[t] > entry_price
            )
            time_hit = bars_held >= hold_max

            if stop_hit or target_hit or time_hit:
                if hour[t] == 0:
                    deferred_exit = True
                else:
                    exits[t] = True
                    in_position = False

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )