import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_bars": (5, 40, "int"),
    "vol_bars": (20, 150, "int"),
    "z_entry": (0.1, 2.0, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, mom_bars, vol_bars, z_entry, hold_bars):
    close = df["close"]

    # Momentum sobre mom_bars barras cerradas (sin usar info futura).
    mom = close / close.shift(mom_bars) - 1.0

    # Volatilidad de los retornos de cierre a cierre sobre vol_bars barras,
    # escalada a la raíz del horizonte de la medición de momentum.
    ret1 = close.pct_change()
    sigma_1bar = ret1.rolling(window=vol_bars, min_periods=vol_bars).std()
    sigma = sigma_1bar * math.sqrt(float(mom_bars))

    z = mom / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df, mom_bars, vol_bars, z_entry, hold_bars):
    ind = indicators(df, mom_bars, vol_bars, z_entry, hold_bars)
    z = ind["z"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    z_vals = z.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if in_position:
            bars_in_trade += 1
            exit_now = False
            # Salida anticipada: el impulso que sostenía el programa se revirtió.
            if valid and zi < 0.0:
                exit_now = True
            # Salida por horizonte fijo del programa de ejecución.
            if bars_in_trade >= hold_bars:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if valid and zi > z_entry:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits