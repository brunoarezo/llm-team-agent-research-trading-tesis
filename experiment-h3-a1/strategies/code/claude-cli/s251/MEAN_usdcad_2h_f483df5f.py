import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "tick_mult": (0.8, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_window, z_entry, tick_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    # Desviacion tipica movil del retorno, desplazada una barra para no
    # usar el propio retorno de la barra actual en su normalizacion.
    sigma_n = ret.rolling(window=vol_window, min_periods=vol_window).std().shift(1)

    # Media movil de volumen, tambien desplazada una barra.
    vol_ma = volume.rolling(window=vol_window, min_periods=vol_window).mean().shift(1)

    z_ret = ret / sigma_n
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma_n"] = sigma_n
    out["z_ret"] = z_ret
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["entry_threshold"] = -z_entry * sigma_n
    out["volume_threshold"] = tick_mult * vol_ma
    return out


def generate_signals(df, vol_window, z_entry, tick_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    sigma_n = ret.rolling(window=vol_window, min_periods=vol_window).std().shift(1)
    vol_ma = volume.rolling(window=vol_window, min_periods=vol_window).mean().shift(1)

    cond_ret = ret <= (-z_entry * sigma_n)
    cond_vol = volume > (tick_mult * vol_ma)
    raw_entry = (cond_ret & cond_vol).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    reference_close = np.nan  # close previo a la barra de entrada

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                # Solo se puede entrar si existe una barra previa de referencia
                if i >= 1:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    reference_close = close_vals[i - 1]
        else:
            bars_held = i - entry_idx
            recovered = close_vals[i] > reference_close
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                reference_close = np.nan

    return entries, exits