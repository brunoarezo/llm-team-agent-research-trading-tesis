import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (10, 60, "int"),
    "n_largo": (60, 200, "int"),
    "vol_k": (0.5, 2.0, "float"),
    "trail_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_corto, n_largo, vol_k, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_corto = close.rolling(n_corto).mean()
    sma_largo = close.rolling(n_largo).mean()

    vol_ma_corto = volume.rolling(n_corto).mean()
    vol_ma_largo = volume.rolling(n_largo).mean()
    vol_ratio = vol_ma_corto / vol_ma_largo

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_corto).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_corto"] = sma_corto
    out["sma_largo"] = sma_largo
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    return out


def generate_signals(df, n_corto, n_largo, vol_k, trail_atr):
    close = df["close"]
    ind = indicators(df, n_corto, n_largo, vol_k, trail_atr)
    sma_corto = ind["sma_corto"]
    sma_largo = ind["sma_largo"]
    vol_ratio = ind["vol_ratio"]
    atr = ind["atr"]

    estructura_alcista = (close > sma_largo) & (sma_corto > sma_largo)
    participacion_creciente = vol_ratio > vol_k
    condicion_entrada = estructura_alcista & participacion_creciente

    n = len(df)
    close_vals = close.to_numpy()
    sma_corto_vals = sma_corto.to_numpy()
    sma_largo_vals = sma_largo.to_numpy()
    atr_vals = atr.to_numpy()
    cond_vals = condicion_entrada.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_close_since_entry = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries[i] = True
                in_position = True
                max_close_since_entry = close_vals[i]
        else:
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            cruce_bajista = (
                not np.isnan(sma_corto_vals[i])
                and not np.isnan(sma_largo_vals[i])
                and sma_corto_vals[i] < sma_largo_vals[i]
            )
            stop_trailing = (
                not np.isnan(atr_vals[i])
                and close_vals[i] < (max_close_since_entry - trail_atr * atr_vals[i])
            )

            if cruce_bajista or stop_trailing:
                exits[i] = True
                in_position = False
                max_close_since_entry = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits