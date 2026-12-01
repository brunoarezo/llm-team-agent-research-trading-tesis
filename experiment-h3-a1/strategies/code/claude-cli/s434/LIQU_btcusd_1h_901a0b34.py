import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_mult": (1.0, 3.5, "float"),
    "vol_lookback": (24, 200, "int"),
    "act_pct": (0.70, 0.98, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, drop_mult, vol_lookback, act_pct, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    # Volatilidad de retornos calculada solo con barras ya cerradas
    # (shift(1) excluye la barra actual del propio cálculo de referencia)
    ret_std = ret.shift(1).rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Umbral de caída dinámico: -drop_mult desviaciones típicas
    drop_threshold = -drop_mult * ret_std

    # Cuantil de actividad (volumen de tics) sobre la ventana histórica cerrada
    vol_quantile = (
        volume.shift(1)
        .rolling(window=vol_lookback, min_periods=vol_lookback)
        .quantile(act_pct)
    )

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["volume"] = volume
    out["vol_quantile"] = vol_quantile
    out["is_capitulation"] = (ret < drop_threshold) & (volume > vol_quantile)
    out["prev_close"] = close.shift(1)

    return out


def generate_signals(df, drop_mult, vol_lookback, act_pct, hold_bars):
    close = df["close"]
    ind = indicators(df, drop_mult, vol_lookback, act_pct, hold_bars)

    capitulation = ind["is_capitulation"].fillna(False)
    prev_close_at_entry = ind["prev_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    recovery_level = np.nan
    cap_idx = capitulation.to_numpy()
    close_vals = close.to_numpy()
    prev_close_vals = prev_close_at_entry.to_numpy()

    for i in range(n):
        if not in_position:
            if cap_idx[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                recovery_level = prev_close_vals[i]
        else:
            bars_held += 1
            recovered = (
                not math.isnan(recovery_level) and close_vals[i] >= recovery_level
            )
            timed_out = bars_held >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                recovery_level = np.nan

    return entries, exits