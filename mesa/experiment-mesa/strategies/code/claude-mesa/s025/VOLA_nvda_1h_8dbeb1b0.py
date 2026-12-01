import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 8, "int"),
    "exp_min": (1.0, 2.5, "float"),
    "hold": (2, 10, "int"),
}


def indicators(df, k, exp_min, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hi_k = high.rolling(k).max()
    lo_k = low.rolling(k).min()
    rng_k = hi_k - lo_k

    tr = high - low
    # ATR30 sobre las 30 barras que TERMINAN en t-k: media de tr shiftada k
    # barras hacia atras, calculada sobre una ventana de 30 que no se solapa
    # con la ventana de medicion [t-k+1..t].
    atr30_at_tk = tr.rolling(30).mean().shift(k)

    threshold = exp_min * atr30_at_tk * math.sqrt(k)
    expansion_ratio = rng_k / atr30_at_tk.replace(0, np.nan) / math.sqrt(k)

    pos_in_range = (close - lo_k) / rng_k.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["hi_k"] = hi_k
    out["lo_k"] = lo_k
    out["rng_k"] = rng_k
    out["atr30_at_tk"] = atr30_at_tk
    out["threshold"] = threshold
    out["expansion_ratio"] = expansion_ratio
    out["pos_in_range"] = pos_in_range
    out["hour"] = df.index.hour
    return out


def generate_signals(df, k, exp_min, hold):
    ind = indicators(df, k, exp_min, hold)
    close = df["close"]
    hour = ind["hour"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_hour_ok = (hour >= 16) & (hour <= 22)
    # barras validas para cerrar (nunca en hour=15 o hour=0)
    exit_hour_ok = (hour >= 16) & (hour <= 22)

    cond_expansion = ind["rng_k"] >= ind["threshold"]
    cond_resolution = ind["pos_in_range"] >= 0.65

    valid = ind["rng_k"].notna() & ind["atr30_at_tk"].notna() & (ind["rng_k"] > 0)

    entry_signal = entry_hour_ok & cond_expansion & cond_resolution & valid

    in_position = False
    entry_idx = None
    frozen_lo_k = None
    frozen_rng_k = None
    bars_since_entry = 0

    idx = df.index
    n = len(idx)

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                frozen_lo_k = ind["lo_k"].iloc[i]
                frozen_rng_k = ind["rng_k"].iloc[i]
                bars_since_entry = 0
        else:
            bars_since_entry = i - entry_idx

            # Solo evaluamos/cerramos en barras operables (hour 16..22).
            if exit_hour_ok.iloc[i]:
                failed_up = False
                if frozen_rng_k is not None and not pd.isna(frozen_rng_k) and frozen_rng_k > 0:
                    failed_up = close.iloc[i] < (frozen_lo_k + 0.50 * frozen_rng_k)

                time_stop = bars_since_entry >= hold

                if failed_up or time_stop:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = None
                    frozen_lo_k = None
                    frozen_rng_k = None
                    bars_since_entry = 0
            # si no es barra operable (hour 15 o 0), se difiere: no se cierra aqui

    return entries, exits