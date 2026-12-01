import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "k_exp": (1.2, 3.0, "float"),
    "close_pos": (0.15, 0.45, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_vol, k_exp, close_pos, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = (high - low)
    tr_n = rng / close
    tr_n_ma = tr_n.rolling(n_vol, min_periods=n_vol).mean()

    # posicion relativa del cierre dentro del rango de la propia barra
    rng_safe = rng.replace(0, np.nan)
    close_rel = (close - low) / rng_safe

    down_close = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["tr_n"] = tr_n
    out["tr_n_ma"] = tr_n_ma
    out["close_rel"] = close_rel
    out["down_close"] = down_close
    out["expansion_ratio"] = tr_n / tr_n_ma

    return out


def generate_signals(df, n_vol, k_exp, close_pos, hold_max):
    ind = indicators(df, n_vol, k_exp, close_pos, hold_max)

    tr_n = ind["tr_n"]
    tr_n_ma = ind["tr_n_ma"]
    close_rel = ind["close_rel"]
    down_close = ind["down_close"].astype(bool)

    valid = tr_n_ma.notna() & close_rel.notna()

    cond_expansion = tr_n > (k_exp * tr_n_ma)
    cond_down = down_close
    cond_low_close = close_rel < close_pos

    entries_raw = valid & cond_expansion & cond_down & cond_low_close
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_idx = -1

    tr_n_vals = tr_n.values
    tr_n_ma_vals = tr_n_ma.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                entry_idx = i
        else:
            bars_in_trade += 1
            vol_normalized = (
                not np.isnan(tr_n_vals[i])
                and not np.isnan(tr_n_ma_vals[i])
                and tr_n_vals[i] < tr_n_ma_vals[i]
            )
            time_exit = bars_in_trade >= hold_max
            if vol_normalized or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits