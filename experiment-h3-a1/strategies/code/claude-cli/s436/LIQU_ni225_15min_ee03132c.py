import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_len": (3, 8, "int"),
    "drop_pct": (0.004, 0.012, "float"),
    "vol_mult": (1.2, 2.0, "float"),
    "hold_bars": (4, 16, "int"),
}


def indicators(df, drop_len, drop_pct, vol_mult, hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    # Retorno acumulado de las últimas drop_len barras (incluyendo la actual)
    cum_return = close / close.shift(drop_len) - 1.0

    # Agotamiento: mínimo actual es el mínimo de las últimas drop_len*3 barras
    lookback = drop_len * 3
    rolling_min_low = low.rolling(lookback, min_periods=lookback).min()
    is_exhaustion_low = (low <= rolling_min_low) & rolling_min_low.notna()

    # Absorción: cierre en el tercio superior del rango de la barra
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range
    close_position = close_position.fillna(0.0)

    # Volumen relativo a la media de las últimas 50 barras (excluyendo la actual, solo pasado)
    avg_volume_50 = volume.rolling(50, min_periods=50).mean()
    volume_ratio = volume / avg_volume_50

    # Close previo al inicio del desplome (para la salida por reversión completada)
    pre_drop_close = close.shift(drop_len)

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["rolling_min_low"] = rolling_min_low
    out["is_exhaustion_low"] = is_exhaustion_low.astype(float)
    out["close_position"] = close_position
    out["volume_ratio"] = volume_ratio
    out["pre_drop_close"] = pre_drop_close

    return out


def generate_signals(df, drop_len, drop_pct, vol_mult, hold_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, drop_len, drop_pct, vol_mult, hold_bars)

    drop_condition = ind["cum_return"] <= -drop_pct
    exhaustion_condition = ind["is_exhaustion_low"] >= 0.5
    absorption_condition = (ind["close_position"] >= (2.0 / 3.0)) & (
        ind["volume_ratio"] >= vol_mult
    )

    entries = (
        drop_condition.fillna(False)
        & exhaustion_condition.fillna(False)
        & absorption_condition.fillna(False)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    pre_drop_close_vals = ind["pre_drop_close"].to_numpy()

    for i in entry_idx:
        target_close = pre_drop_close_vals[i]
        invalidation_low = low_vals[i]
        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j  # por defecto: salida por tiempo (hold_bars)

        for j in range(i + 1, max_j + 1):
            reversion_done = (
                not math.isnan(target_close) and close_vals[j] >= target_close
            )
            invalidated = close_vals[j] < invalidation_low
            if reversion_done or invalidated:
                exit_j = j
                break

        exits.iloc[exit_j] = True

    return entries, exits