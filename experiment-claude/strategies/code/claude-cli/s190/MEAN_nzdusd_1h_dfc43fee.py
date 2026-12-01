import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "vol_n": (8, 40, "int"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, n, k, vol_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Media y desviacion del cierre calculadas con datos hasta la barra
    # anterior (shift(1) tras el rolling evita usar la barra actual).
    mu_n = close.rolling(window=n, min_periods=n).mean().shift(1)
    sd_n = close.rolling(window=n, min_periods=n).std().shift(1)

    # Media de volumen (proxy de actividad de tics), tambien hasta la
    # barra anterior.
    vol_ma = volume.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)

    lower_band = mu_n - k * sd_n

    out = pd.DataFrame(index=df.index)
    out["mu_n"] = mu_n
    out["sd_n"] = sd_n
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["dist_to_mu"] = close - mu_n
    return out


def generate_signals(df, n, k, vol_n, hold_max):
    ind = indicators(df, n, k, vol_n, hold_max)

    close = df["close"].values
    volume = df["volume"].values
    mu_n = ind["mu_n"].values
    lower_band = ind["lower_band"].values
    vol_ma = ind["vol_ma"].values

    n_bars = len(df)
    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    # Condicion de entrada: sobreextension a la baja (banda inferior)
    # con actividad de tics (volumen) por debajo de su media reciente.
    valid = ~np.isnan(lower_band) & ~np.isnan(vol_ma)
    entry_cond = valid & (close < lower_band) & (volume < vol_ma)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            revert = (not np.isnan(mu_n[i])) and (close[i] >= mu_n[i])
            timed_out = bars_held >= hold_max
            if revert or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits