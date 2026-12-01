import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "vol_pct": (70.0, 95.0, "float"),
    "k_sigma": (1.0, 3.0, "float"),
    "close_pos_max": (0.15, 0.45, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, vol_n, vol_pct, k_sigma, close_pos_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    vol_n_i = int(vol_n)
    vol_t = log_ret.rolling(window=vol_n_i, min_periods=vol_n_i).std()

    # Percentil histórico de vol_t sobre las últimas 500 barras, sin usar
    # información futura: rolling quantile alineado a la barra actual.
    lookback = 500
    vol_percentile_thresh = vol_t.rolling(
        window=lookback, min_periods=vol_n_i
    ).quantile(vol_pct / 100.0)

    eps = 1e-12
    close_pos = (close - low) / (high - low + eps)

    bar_ret = log_ret  # retorno de la barra actual (close_t / close_t-1)
    ret_magnitude_sigma = bar_ret.abs() / (vol_t + eps)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_t"] = vol_t
    out["vol_percentile_thresh"] = vol_percentile_thresh
    out["close_pos"] = close_pos
    out["ret_magnitude_sigma"] = ret_magnitude_sigma
    out["bar_ret"] = bar_ret
    return out


def generate_signals(df, vol_n, vol_pct, k_sigma, close_pos_max, hold_bars):
    ind = indicators(df, vol_n, vol_pct, k_sigma, close_pos_max, hold_bars)

    cond_a = ind["vol_t"] >= ind["vol_percentile_thresh"]
    cond_b = (ind["bar_ret"] < 0) & (ind["bar_ret"].abs() > k_sigma * ind["vol_t"])
    cond_c = ind["close_pos"] < close_pos_max

    entries = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"]
    close = df["close"]

    hold_bars_i = int(hold_bars)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_high = high.iloc[i]
        time_exit = min(i + hold_bars_i, n - 1)
        # Buscar salida anticipada: close supera el high de la barra de entrada
        early_exit = None
        end_search = min(i + hold_bars_i, n - 1)
        for j in range(i + 1, end_search + 1):
            if close.iloc[j] > entry_high:
                early_exit = j
                break
        exit_pos = early_exit if early_exit is not None else time_exit
        exits.iloc[exit_pos] = True

    return entries, exits