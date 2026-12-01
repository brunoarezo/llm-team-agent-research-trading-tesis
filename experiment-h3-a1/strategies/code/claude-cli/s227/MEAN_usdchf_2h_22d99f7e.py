import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sigma_n": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "vol_n": (10, 80, "int"),
    "tic_max": (0.3, 1.2, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, sigma_n, k_sigma, vol_n, tic_max, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las dos últimas barras cerradas.
    ret2 = close.pct_change(2)

    # Desviación de ese retorno de dos barras sobre una ventana móvil.
    ret2_std = ret2.rolling(sigma_n, min_periods=sigma_n).std()

    # Umbral negativo (banda inferior) para detectar caídas anómalas.
    threshold = -k_sigma * ret2_std

    # Actividad de tics (proxy: volumen) acumulada en las dos últimas barras.
    vol2 = volume.rolling(2, min_periods=2).sum()

    # Mediana de volumen por barra sobre una ventana móvil, escalada a 2 barras.
    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    vol_threshold = vol_median * 2.0 * tic_max

    # Cierre previo al inicio de las dos barras de caída (referencia de recuperación).
    ref_close = close.shift(2)

    out = pd.DataFrame(
        {
            "ret2": ret2,
            "ret2_std": ret2_std,
            "threshold": threshold,
            "vol2": vol2,
            "vol_median": vol_median,
            "vol_threshold": vol_threshold,
            "ref_close": ref_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sigma_n, k_sigma, vol_n, tic_max, hold_max):
    ind = indicators(df, sigma_n, k_sigma, vol_n, tic_max, hold_max)
    close = df["close"]
    n = len(df)

    entry_cond = (ind["ret2"] < ind["threshold"]) & (ind["vol2"] < ind["vol_threshold"])
    entry_cond = entry_cond.fillna(False)

    entry_cond_vals = entry_cond.values
    close_vals = close.values
    ref_close_vals = ind["ref_close"].values

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    ref_close_val = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i] and not np.isnan(ref_close_vals[i]):
                in_position = True
                bars_held = 0
                ref_close_val = ref_close_vals[i]
                entries_vals[i] = True
        else:
            bars_held += 1
            recovered = close_vals[i] > ref_close_val
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits_vals[i] = True
                in_position = False

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits