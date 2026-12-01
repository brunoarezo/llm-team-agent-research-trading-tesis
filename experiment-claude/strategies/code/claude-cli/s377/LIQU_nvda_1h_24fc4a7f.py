import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.05, 0.4, "float"),
    "mult_vol": (1.2, 3.5, "float"),
    "vol_period": (20, 80, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, umbral_cierre, mult_vol, vol_period, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_seguro = rango.replace(0, np.nan)
    posicion_cierre = (close - low) / rango_seguro

    vol_sma = volume.rolling(vol_period, min_periods=vol_period).mean()
    vol_ratio = volume / vol_sma

    bajista = close < close.shift(1)

    out = pd.DataFrame(
        {
            "posicion_cierre": posicion_cierre,
            "vol_sma": vol_sma,
            "vol_ratio": vol_ratio,
            "bajista": bajista.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_cierre, mult_vol, vol_period, hold_bars):
    ind = indicators(df, umbral_cierre, mult_vol, vol_period, hold_bars)

    posicion_cierre_prev = ind["posicion_cierre"].shift(1)
    vol_ratio_prev = ind["vol_ratio"].shift(1)
    bajista_prev = ind["bajista"].shift(1)
    high_senal = df["high"].shift(1)

    entries = (
        (posicion_cierre_prev < umbral_cierre)
        & (vol_ratio_prev > mult_vol)
        & (bajista_prev == 1.0)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    high_signal_vals = high_senal.to_numpy()

    for i in entry_idx:
        target_time_exit = i + hold_bars
        exit_pos = None
        limit = min(n, target_time_exit + 1)
        for j in range(i + 1, limit):
            if not np.isnan(high_signal_vals[j]) and close_vals[j] > high_signal_vals[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = min(target_time_exit, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits