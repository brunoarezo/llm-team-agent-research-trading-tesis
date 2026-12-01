import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 60, "int"),          # ventana de barras previas para detectar el barrido de minimo / objetivo de maximo
    "rec_frac": (0.2, 0.9, "float"),  # fraccion del rango de la barra que debe recuperar el cierre
    "mult": (1.2, 4.0, "float"),  # multiplicador de volumen sobre la media para confirmar el pico de tics
    "m": (5, 60, "int"),          # ventana de barras previas para la media de volumen
    "hold_max": (2, 40, "int"),   # numero maximo de barras en posicion antes de forzar la salida
}


def indicators(df, k, rec_frac, mult, m, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # minimo y maximo de las k barras PREVIAS a la actual (ventana cerrada, sin la barra en curso)
    prior_low_min = low.shift(1).rolling(window=k, min_periods=k).min()
    prior_high_max = high.shift(1).rolling(window=k, min_periods=k).max()

    # media de volumen de las m barras PREVIAS a la actual
    vol_avg = volume.shift(1).rolling(window=m, min_periods=m).mean()

    # nivel de recuperacion dentro de la barra actual: low + (high-low)*rec_frac
    bar_range = high - low
    safe_range = bar_range.where(bar_range > 0)
    recovery_level = low + bar_range * rec_frac

    # ratio continuo de donde cierra el precio dentro del rango de la barra (0 = en el low, 1 = en el high)
    recovery_ratio = (close - low) / safe_range

    # ratio continuo de volumen actual sobre la media previa
    volume_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["prior_low_min"] = prior_low_min
    out["prior_high_max"] = prior_high_max
    out["vol_avg"] = vol_avg
    out["recovery_level"] = recovery_level
    out["recovery_ratio"] = recovery_ratio
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, k, rec_frac, mult, m, hold_max):
    ind = indicators(df, k, rec_frac, mult, m, hold_max)

    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # 1) barrido: el low de la barra rompe por debajo del minimo de las k barras previas
    swept_low = low < ind["prior_low_min"]

    # 2) recuperacion: el cierre queda por encima del nivel de recuperacion de esa misma barra
    recovered = close > ind["recovery_level"]

    # 3) pico de tics: volumen muy por encima de la media previa
    vol_spike = volume > (mult * ind["vol_avg"])

    valid = ind["prior_low_min"].notna() & ind["vol_avg"].notna()

    entry_signal = (swept_low & recovered & vol_spike & valid).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    target_arr = ind["prior_high_max"].to_numpy()
    entry_arr = entry_signal.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_low_level = np.nan
    target_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                in_position = True
                entry_bar = i
                entry_low_level = low_arr[i]
                target_level = target_arr[i]
                entries_out[i] = True
        else:
            bars_held = i - entry_bar
            hit_target = (not np.isnan(target_level)) and close_arr[i] >= target_level
            hit_stop = close_arr[i] < entry_low_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_out[i] = True
                in_position = False
                entry_bar = -1
                entry_low_level = np.nan
                target_level = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits