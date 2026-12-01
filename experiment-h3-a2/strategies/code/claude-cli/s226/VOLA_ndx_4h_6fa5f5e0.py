import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "k_sigma": (1.0, 2.5, "float"),
    "pct_cierre": (0.10, 0.40, "float"),
    "trend_n": (100, 300, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, vol_n, k_sigma, pct_cierre, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng  # posición del cierre dentro del rango high-low de la barra

    sma_trend = close.rolling(trend_n).mean()

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    thresh_ret = -k_sigma * vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["thresh_ret"] = thresh_ret
    out["close_pos"] = close_pos
    out["sma_trend"] = sma_trend
    out["atr20"] = atr20
    return out


def generate_signals(df, vol_n, k_sigma, pct_cierre, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, vol_n, k_sigma, pct_cierre, trend_n, hold_max)

    capitulacion = ind["ret"] < ind["thresh_ret"]
    cierre_bajo = ind["close_pos"] <= pct_cierre
    tendencia_alcista = close > ind["sma_trend"]

    entry_signal = (
        capitulacion.fillna(False)
        & cierre_bajo.fillna(False)
        & tendencia_alcista.fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    atr_vals = ind["atr20"].values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low_stop = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                atr_i = atr_vals[i]
                if np.isnan(atr_i):
                    continue
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high_vals[i]
                entry_low_stop = low_vals[i] - 1.0 * atr_i
                bars_held = 0
        else:
            bars_held += 1
            close_i = close_vals[i]
            hit_target = close_i > entry_high
            hit_stop = close_i < entry_low_stop
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low_stop = np.nan
                bars_held = 0

    return entries, exits