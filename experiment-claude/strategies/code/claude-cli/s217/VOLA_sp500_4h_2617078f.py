import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (5, 40, "int"),
    "k_exp": (1.2, 4.0, "float"),
    "trend_len": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_len, k_exp, trend_len, hold_bars):
    # Rango relativo de cada barra (true range simplificado sobre la propia barra)
    tr = (df["high"] - df["low"]) / df["close"]

    # Norma de volatilidad: media móvil del rango relativo (solo pasado)
    vol_norm = tr.rolling(vol_len, min_periods=vol_len).mean()

    # Umbral de expansión extrema = k_exp veces la norma
    threshold = k_exp * vol_norm

    # Filtro de estructura alcista: SMA de cierre
    trend_sma = df["close"].rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["vol_norm"] = vol_norm
    out["threshold"] = threshold
    out["trend_sma"] = trend_sma
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, vol_len, k_exp, trend_len, hold_bars):
    ind = indicators(df, vol_len, k_exp, trend_len, hold_bars)

    # Barra cerrada con expansión extrema, a la baja (liquidación) y dentro de estructura alcista
    expansion = ind["tr"] > ind["threshold"]
    down_bar = df["close"] < df["open"]
    uptrend = df["close"] > ind["trend_sma"]

    signal_raw = (expansion & down_bar & uptrend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    sig = signal_raw.to_numpy()

    in_position = False
    bars_held = 0
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            target_hit = close[i] > signal_high
            time_exit = bars_held >= hold_bars
            if target_hit or time_exit:
                exits.iloc[i] = True
                in_position = False

        # Entrada en la apertura de la barra siguiente a la barra de señal (i-1)
        if (not in_position) and i >= 1 and sig[i - 1] and not exits.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            signal_high = high[i - 1]
            bars_held = 0

    return entries, exits