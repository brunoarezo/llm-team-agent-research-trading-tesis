import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent": (10, 40, "int"),
    "hold": (3, 15, "int"),
    "k_tp": (0.5, 4.0, "float"),
    "k_sl": (0.5, 4.0, "float"),
}


def indicators(df, vent, hold, k_tp, k_sl):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    rango_t1 = rango.shift(1)
    rango_t2 = rango.shift(2)

    contraccion = (rango < rango_t1) & (rango_t1 < rango_t2)

    midpoint = (high + low) / 2.0
    cierre_alto = close > midpoint

    rango_media = rango.rolling(vent, min_periods=vent).mean()
    rango_bajo = rango < rango_media

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vent, min_periods=vent).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_t1"] = rango_t1
    out["rango_t2"] = rango_t2
    out["contraccion"] = contraccion.astype(float)
    out["midpoint"] = midpoint
    out["cierre_alto"] = cierre_alto.astype(float)
    out["rango_media"] = rango_media
    out["rango_bajo"] = rango_bajo.astype(float)
    out["atr"] = atr

    return out


def generate_signals(df, vent, hold, k_tp, k_sl):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rango = high - low
    rango_t1 = rango.shift(1)
    rango_t2 = rango.shift(2)

    contraccion = (rango < rango_t1) & (rango_t1 < rango_t2)

    midpoint = (high + low) / 2.0
    cierre_alto = close > midpoint

    rango_media = rango.rolling(vent, min_periods=vent).mean()
    rango_bajo = rango < rango_media

    setup = contraccion & cierre_alto & rango_bajo

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vent, min_periods=vent).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    setup_vals = setup.fillna(False).to_numpy()
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            # señal detectada en barra i-1 (cerrada), entrada en apertura de i
            if i >= 1 and setup_vals[i - 1]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                continue
        else:
            bars_held = i - entry_idx
            atr_ref = atr_vals[entry_idx]
            exit_now = False

            if bars_held >= hold:
                exit_now = True

            if not exit_now and not np.isnan(atr_ref):
                tp_level = entry_price + k_tp * atr_ref
                sl_level = entry_price - k_sl * atr_ref
                if close_vals[i] > tp_level or close_vals[i] < sl_level:
                    exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits