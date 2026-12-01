import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 80, "int"),
    "drop_mult": (1.0, 4.0, "float"),
    "quiet_mult": (0.3, 1.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, vol_window, drop_mult, quiet_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(vol_window).std()
    vol_norm = volume.rolling(vol_window).mean()
    roll_min = close.rolling(vol_window).min()

    drop_threshold = -drop_mult * sigma
    quiet_threshold = quiet_mult * vol_norm

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["vol_norm"] = vol_norm
    out["roll_min"] = roll_min
    out["drop_threshold"] = drop_threshold
    out["quiet_threshold"] = quiet_threshold
    return out


def generate_signals(df, vol_window, drop_mult, quiet_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    sigma = ret.rolling(vol_window).std()
    vol_norm = volume.rolling(vol_window).mean()
    roll_min = close.rolling(vol_window).min()

    # Todo referido a la barra previa ya cerrada (shift(1)) para no usar
    # información que no estaba disponible en el momento de decidir.
    ret_prev = ret.shift(1)
    sigma_prev = sigma.shift(1)
    volume_prev = volume.shift(1)
    vol_norm_prev = vol_norm.shift(1)
    close_prev = close.shift(1)
    roll_min_prev = roll_min.shift(1)

    cond_drop = ret_prev < (-drop_mult * sigma_prev)
    cond_quiet = volume_prev < (quiet_mult * vol_norm_prev)
    cond_structure = close_prev > roll_min_prev

    entries = cond_drop & cond_quiet & cond_structure
    entries = entries.fillna(False)

    # Salida: el precio recupera el nivel previo al desplazamiento bajista
    # (se deshace el desequilibrio) o, como tope temporal, hold_max barras
    # después de la señal de entrada.
    recovery_exit = close > close.shift(1)
    time_stop_exit = entries.shift(hold_max, fill_value=False)

    exits = recovery_exit.fillna(False) | time_stop_exit.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits