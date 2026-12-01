import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 40, "int"),          # periodo de la SMA de momentum y de la pendiente
    "v": (10, 40, "int"),          # ventana de volatilidad para normalizar el momentum
    "z_umbral": (0.5, 3.0, "float"),  # umbral de entrada sobre el momentum normalizado
    "max_hold": (5, 40, "int"),    # barras máximas en posición
}


def indicators(df, n, v, z_umbral, max_hold):
    close = df["close"]

    sma = close.rolling(n).mean()
    mom = close - sma

    ret = close.pct_change()
    vol = ret.rolling(v).std()
    vol_safe = vol.replace(0.0, np.nan)

    z = mom / (vol_safe * close)

    sma_prev = sma.shift(n)
    sma_slope = sma - sma_prev

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["mom"] = mom
    out["vol"] = vol
    out["z"] = z
    out["sma_slope"] = sma_slope
    out["z_umbral"] = z_umbral
    out["max_hold"] = max_hold
    return out


def generate_signals(df, n, v, z_umbral, max_hold):
    ind = indicators(df, n, v, z_umbral, max_hold)
    z = ind["z"]
    sma_slope = ind["sma_slope"]

    raw_entry = (z > z_umbral) & (sma_slope > 0)
    raw_entry = raw_entry.fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n_bars):
        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            z_i = z.iloc[i]
            momentum_agotado = (not pd.isna(z_i)) and (z_i < 0.0)
            tiempo_agotado = bars_held >= max_hold
            if momentum_agotado or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits