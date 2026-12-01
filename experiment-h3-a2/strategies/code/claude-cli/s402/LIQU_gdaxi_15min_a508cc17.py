import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_window": (50, 500, "int"),
    "low_pct": (5, 35, "float"),
    "disp_bars": (2, 8, "int"),
    "disp_mult": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, act_window, low_pct, disp_bars, disp_mult, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Percentil bajo del volumen reciente (ventana de actividad)
    vol_low_threshold = volume.rolling(act_window, min_periods=act_window).quantile(
        low_pct / 100.0
    )

    # Mediana del volumen reciente (nivel de "profundidad normal")
    vol_median = volume.rolling(act_window, min_periods=act_window).median()

    # Retorno de 1 barra y su desviación típica reciente
    ret_1 = close.pct_change()
    ret_std = ret_1.rolling(act_window, min_periods=act_window).std()

    # Retorno acumulado de las últimas disp_bars barras (desplazamiento)
    cum_disp = close.pct_change(disp_bars)

    # Umbral de desplazamiento mínimo exigido (negativo)
    disp_threshold = -disp_mult * ret_std

    out = pd.DataFrame(index=df.index)
    out["vol_low_threshold"] = vol_low_threshold
    out["vol_median"] = vol_median
    out["ret_std"] = ret_std
    out["cum_disp"] = cum_disp
    out["disp_threshold"] = disp_threshold
    out["volume"] = volume
    return out


def generate_signals(df, act_window, low_pct, disp_bars, disp_mult, hold_max):
    close = df["close"]
    volume = df["volume"]
    ind = indicators(df, act_window, low_pct, disp_bars, disp_mult, hold_max)

    thin_volume = volume < ind["vol_low_threshold"]
    price_down = close < close.shift(1)
    displaced = ind["cum_disp"] < ind["disp_threshold"]

    valid = ind["vol_low_threshold"].notna() & ind["ret_std"].notna() & ind["cum_disp"].notna()

    entries = thin_volume & price_down & displaced & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    vol_median_vals = ind["vol_median"].values
    volume_vals = volume.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            depth_returned = (
                not np.isnan(vol_median_vals[i])
                and volume_vals[i] > vol_median_vals[i]
            )
            if depth_returned or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i

    return entries, exits