import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (1.0, 4.5, "float"),
    "ratio_tics": (1.0, 4.0, "float"),
    "n_vol": (20, 250, "int"),
    "hold_bars": (2, 24, "int"),
    "retroceso_pct": (0.2, 0.9, "float"),
}


def indicators(df, k_sigma, ratio_tics, n_vol, hold_bars, retroceso_pct):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    open_ = df["open"]
    volume = df["volume"]

    ret = close.pct_change()

    # desviacion tipica y mediana de volumen sobre las n_vol barras PREVIAS
    # (excluyendo la barra actual: shift(1) antes del rolling)
    roll_std = ret.shift(1).rolling(n_vol, min_periods=n_vol).std()
    roll_vol_median = volume.shift(1).rolling(n_vol, min_periods=n_vol).median()

    threshold_ret = -k_sigma * roll_std
    vol_ratio = volume / roll_vol_median

    is_crash_bar = (ret < threshold_ret) & (vol_ratio > ratio_tics)
    is_crash_bar = is_crash_bar.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["roll_std"] = roll_std
    out["roll_vol_median"] = roll_vol_median
    out["threshold_ret"] = threshold_ret
    out["vol_ratio"] = vol_ratio
    out["is_crash_bar"] = is_crash_bar
    out["crash_low"] = low.where(is_crash_bar)
    out["crash_range"] = (high - low).where(is_crash_bar)
    out["retroceso_target"] = (low + retroceso_pct * (high - low)).where(is_crash_bar)

    return out


def generate_signals(df, k_sigma, ratio_tics, n_vol, hold_bars, retroceso_pct):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    open_ = df["open"]

    ind = indicators(df, k_sigma, ratio_tics, n_vol, hold_bars, retroceso_pct)
    is_crash_bar = ind["is_crash_bar"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    crash_positions = np.where(is_crash_bar.values)[0]

    in_position = False
    entry_pos = None
    position_end_limit = -1  # no permitir nuevas entradas mientras hay posicion abierta

    # Para cada barra de liquidacion, buscar entrada en las 3 barras siguientes
    i_crash_ptr = 0
    crash_list = list(crash_positions)

    pos = 0
    active_trade_end = -1
    while pos < n:
        if pos <= active_trade_end:
            pos += 1
            continue

        if is_crash_bar.iloc[pos]:
            crash_low_val = low.iloc[pos]
            crash_high_val = high.iloc[pos]
            crash_range = crash_high_val - crash_low_val
            target_level = crash_low_val + retroceso_pct * crash_range

            entry_idx = None
            # buscar en las 3 barras siguientes
            for offset in range(1, 4):
                j = pos + offset
                if j >= n:
                    break
                cond_no_new_low = low.iloc[j] >= crash_low_val
                cond_bullish = close.iloc[j] > open_.iloc[j]
                if cond_no_new_low and cond_bullish:
                    entry_idx = j
                    break

            if entry_idx is not None:
                entries.iloc[entry_idx] = True
                # definir salida: hold_bars tras la entrada, o retroceso_pct alcanzado antes
                exit_idx = None
                max_hold_idx = min(entry_idx + hold_bars, n - 1)
                for k in range(entry_idx, max_hold_idx + 1):
                    if k == entry_idx:
                        continue
                    if high.iloc[k] >= target_level:
                        exit_idx = k
                        break
                if exit_idx is None:
                    exit_idx = max_hold_idx

                exits.iloc[exit_idx] = True
                active_trade_end = exit_idx
                pos = exit_idx + 1
                continue

        pos += 1

    return entries, exits