import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q": (1.0, 3.0, "float"),
    "ret": (0.1, 0.7, "float"),
    "tp_atr": (1.0, 5.0, "float"),
    "hold": (2, 12, "int"),
}


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, q, ret, tp_atr, hold):
    atr = _atr(df, 14)
    atr_prev = atr.shift(1)

    rng = df["high"] - df["low"]
    is_bull = df["close"] > df["open"]
    close_pos_ok = df["close"] >= (df["low"] + 0.70 * rng)
    range_ok = rng >= (q * atr_prev)

    is_spike = (range_ok & is_bull & close_pos_ok).fillna(False)

    spike_low = df["low"].where(is_spike)
    spike_high = df["high"].where(is_spike)
    spike_rng = rng.where(is_spike)

    # Valores de la barra de spike, propagados una barra para evaluar retencion en t = s+1
    spike_low_prev = spike_low.shift(1)
    spike_rng_prev = spike_rng.shift(1)
    was_spike_prev = is_spike.shift(1).fillna(False)

    retention_level = spike_low_prev + ret * spike_rng_prev
    retained = (was_spike_prev & (df["close"] >= retention_level)).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["range"] = rng
    out["range_over_atr"] = rng / atr_prev
    out["is_spike"] = is_spike.astype(float)
    out["spike_low_prev"] = spike_low_prev
    out["retention_level"] = retention_level
    out["retained"] = retained.astype(float)
    return out


def generate_signals(df, q, ret, tp_atr, hold):
    n = len(df)
    ind = indicators(df, q, ret, tp_atr, hold)

    was_spike_prev = ind["is_spike"].shift(1).fillna(0).astype(bool)
    retained = ind["retained"].astype(bool)

    # senal de continuacion confirmada en la barra t = s+1 (ya cerrada)
    signal_t = (was_spike_prev & retained).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_spike_low = pd.Series(np.nan, index=df.index)
    entry_price_arr = pd.Series(np.nan, index=df.index)
    entry_atr_arr = pd.Series(np.nan, index=df.index)

    atr14 = ind["atr14"]
    spike_low_prev = ind["spike_low_prev"]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    spike_floor = np.nan
    target_price = np.nan
    bars_held = 0

    sig_positions = np.where(signal_t.values)[0]
    sig_set = set(sig_positions.tolist())

    for i in range(n):
        if not in_position:
            # la entrada ocurre en la apertura de la barra i, si la senal se confirmo en la barra i-1
            if (i - 1) in sig_set:
                # la barra i es la de ejecucion de entrada; el spike fue en (i-1)-1 = i-2,
                # el nivel spike_low_prev de la barra (i-1) ya referencia al spike correspondiente
                sl = spike_low_prev.iloc[i - 1]
                atr_at_signal = atr14.iloc[i - 1]
                if pd.notna(sl) and pd.notna(atr_at_signal) and pd.notna(df["open"].iloc[i]):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = df["open"].iloc[i]
                    spike_floor = sl
                    target_price = entry_price + tp_atr * atr_at_signal
                    bars_held = 0
        else:
            bars_held = i - entry_idx
            close_i = df["close"].iloc[i]

            cond_floor = pd.notna(close_i) and close_i < spike_floor
            cond_tp = pd.notna(close_i) and close_i >= target_price
            cond_hold = bars_held >= hold

            if cond_floor or cond_tp or cond_hold:
                exit_bar = i + 1
                if exit_bar < n:
                    exits.iloc[exit_bar] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                spike_floor = np.nan
                target_price = np.nan
                bars_held = 0

    return entries, exits