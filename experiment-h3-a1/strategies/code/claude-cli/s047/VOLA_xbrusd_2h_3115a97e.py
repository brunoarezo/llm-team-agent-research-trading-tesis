import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "exp_k": (1.0, 3.0, "float"),
    "close_pos_thresh": (0.2, 0.5, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def indicators(df, atr_period, exp_k, close_pos_thresh, hold_bars, stop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de las n barras ANTERIORES, excluyendo la barra actual.
    atr_n = tr.shift(1).rolling(window=atr_period, min_periods=atr_period).mean()

    rng = (high - low)
    close_pos = (close - low) / rng.replace(0, np.nan)
    expansion_ratio = tr / atr_n.replace(0, np.nan)

    down_close = (close < close.shift(1)).fillna(False)
    lower_third = (close_pos < close_pos_thresh).fillna(False)
    is_expansion = (tr > exp_k * atr_n).fillna(False)

    is_expansion_bar = (is_expansion & lower_third & down_close).astype(float)

    stop_level_ref = low - stop_k * atr_n
    target_level_ref = (high + low) / 2.0
    rolling_low_hold = low.rolling(window=hold_bars, min_periods=1).min()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_n"] = atr_n
    out["close_pos"] = close_pos
    out["expansion_ratio"] = expansion_ratio
    out["is_expansion_bar"] = is_expansion_bar
    out["stop_level_ref"] = stop_level_ref
    out["target_level_ref"] = target_level_ref
    out["rolling_low_hold"] = rolling_low_hold
    return out


def generate_signals(df, atr_period, exp_k, close_pos_thresh, hold_bars, stop_k):
    ind = indicators(df, atr_period, exp_k, close_pos_thresh, hold_bars, stop_k)

    n = len(df)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    atr_n = ind["atr_n"].to_numpy(dtype=float)
    is_expansion_bar = ind["is_expansion_bar"].to_numpy(dtype=float) > 0.5

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    anchor_mid = np.nan
    stop_level_value = np.nan

    pending_entry = False
    pending_entry_index = -1
    pending_anchor_mid = np.nan
    pending_stop_level = np.nan

    for i in range(n):
        # 1) Ejecuta una entrada ya programada, en la apertura de esta barra.
        if pending_entry and i == pending_entry_index:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            anchor_mid = pending_anchor_mid
            stop_level_value = pending_stop_level
            pending_entry = False
            continue

        # 2) Si hay posición abierta, evalúa condiciones de salida con la barra cerrada i.
        if in_position:
            bars_in_trade += 1
            hit_target = high[i] >= anchor_mid
            hit_stop = close[i] <= stop_level_value
            hit_hold = bars_in_trade >= hold_bars
            if hit_target or hit_stop or hit_hold:
                exits[i] = True
                in_position = False
            continue

        # 3) Sin posición ni entrada pendiente: busca confirmación usando solo barras cerradas.
        if (not pending_entry) and i >= 1:
            prev = i - 1
            if (
                is_expansion_bar[prev]
                and not np.isnan(atr_n[prev])
                and close[i] > low[prev]
            ):
                anchor_low_val = low[prev]
                anchor_high_val = high[prev]
                mid = (anchor_low_val + anchor_high_val) / 2.0
                stop_val = anchor_low_val - stop_k * atr_n[prev]
                if i + 1 < n:
                    pending_entry = True
                    pending_entry_index = i + 1
                    pending_anchor_mid = mid
                    pending_stop_level = stop_val

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s