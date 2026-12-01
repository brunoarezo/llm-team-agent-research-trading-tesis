import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (8, 40, "int"),
    "penetracion_atr": (0.05, 1.0, "float"),
    "atr_period": (5, 30, "int"),
    "invalidacion_atr": (0.1, 1.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, lookback, penetracion_atr, atr_period, invalidacion_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()

    # mínimo y máximo de las 'lookback' barras anteriores, excluyendo la actual
    low_n_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    high_n_prev = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    atr_prev = atr.shift(1)

    penetracion = low_n_prev - low  # positivo si barrió el mínimo
    penetracion_min_req = penetracion_atr * atr_prev

    mid_bar = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["low_n_prev"] = low_n_prev
    out["high_n_prev"] = high_n_prev
    out["penetracion"] = penetracion
    out["penetracion_min_req"] = penetracion_min_req
    out["mid_bar"] = mid_bar
    out["barrio_minimo"] = low < low_n_prev
    out["recupero_cierre"] = close > low_n_prev
    out["penetracion_material"] = penetracion >= penetracion_min_req
    out["cierre_mitad_superior"] = close > mid_bar

    return out


def generate_signals(df, lookback, penetracion_atr, atr_period, invalidacion_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, lookback, penetracion_atr, atr_period, invalidacion_atr, hold_max)

    low_n_prev = ind["low_n_prev"]
    high_n_prev = ind["high_n_prev"]
    atr = ind["atr"]

    entry_cond = (
        ind["barrio_minimo"]
        & ind["recupero_cierre"]
        & ind["penetracion_material"]
        & ind["cierre_mitad_superior"]
        & low_n_prev.notna()
        & atr.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    target_high = np.nan
    entry_atr = np.nan

    entry_positions = np.where(entry_cond.values)[0]
    entry_set = set(entry_positions.tolist())

    close_vals = close.values
    low_vals = low.values
    high_n_prev_vals = high_n_prev.values
    atr_vals = atr.values
    low_n_prev_vals = low_n_prev.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(target_high) and close_vals[i] > target_high:
                exit_now = True
            elif not np.isnan(entry_atr) and close_vals[i] < (entry_low - invalidacion_atr * entry_atr):
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                target_high = np.nan
                entry_atr = np.nan
                # permitir reentrada en la misma barra de salida si vuelve a cumplirse
                if i in entry_set and not in_position:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_low = low_vals[i]
                    target_high = high_n_prev_vals[i]
                    entry_atr = atr_vals[i]
            continue

        if i in entry_set:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_low = low_vals[i]
            target_high = high_n_prev_vals[i]
            entry_atr = atr_vals[i]

    return entries, exits