import pandas as pd
import numpy as np

PARAM_SPACE = {
    "shock_bars": (2, 8, "int"),
    "sigma_len": (30, 150, "int"),
    "k_sigma": (0.75, 3.0, "float"),
    "max_hold": (3, 30, "int"),
}


def indicators(df_a, df_b, shock_bars, sigma_len, k_sigma, max_hold):
    # df_a = ndx, df_b = sp500
    close_ndx = df_a["close"]
    close_spx = df_b["close"]

    ret_ndx = close_ndx.pct_change(shock_bars)
    ret_spx = close_spx.pct_change(shock_bars)

    bar_ret_spx = close_spx.pct_change(1)
    sigma = bar_ret_spx.rolling(sigma_len).std() * np.sqrt(shock_bars)

    rel_spread = ret_ndx - ret_spx

    shock_threshold = -k_sigma * sigma

    out = pd.DataFrame(index=df_a.index)
    out["ret_ndx"] = ret_ndx
    out["ret_spx"] = ret_spx
    out["sigma"] = sigma
    out["shock_threshold"] = shock_threshold
    out["rel_spread"] = rel_spread
    out["shock_event"] = ret_spx < shock_threshold
    out["ndx_underperformed"] = ret_ndx < ret_spx
    return out


def generate_signals(df_a, df_b, shock_bars, sigma_len, k_sigma, max_hold):
    ind = indicators(df_a, df_b, shock_bars, sigma_len, k_sigma, max_hold)

    close_ndx = df_a["close"]
    close_spx = df_b["close"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    shock_signal = (ind["shock_event"] & ind["ndx_underperformed"]).to_numpy()
    shock_ret_spx = ind["ret_spx"].to_numpy()
    threshold = ind["shock_threshold"].to_numpy()
    valid = ~(np.isnan(shock_ret_spx) | np.isnan(threshold))

    ndx_vals = close_ndx.to_numpy(dtype=float)
    spx_vals = close_spx.to_numpy(dtype=float)

    in_position = False
    entry_idx = -1
    entry_ndx = np.nan
    entry_spx = np.nan

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid[i] and shock_signal[i]:
                entries_long_arr[i] = True
                in_position = True
                entry_idx = i
                entry_ndx = ndx_vals[i]
                entry_spx = spx_vals[i]
        else:
            bars_held = i - entry_idx

            rel_since_entry = np.nan
            if entry_ndx > 0 and entry_spx > 0 and not np.isnan(ndx_vals[i]) and not np.isnan(spx_vals[i]):
                rel_since_entry = (ndx_vals[i] / entry_ndx - 1.0) - (spx_vals[i] / entry_spx - 1.0)

            recovered = (not np.isnan(rel_since_entry)) and rel_since_entry > 0.0
            timed_out = bars_held >= max_hold
            deepening = valid[i] and shock_signal[i]

            if recovered or timed_out or deepening:
                exits_long_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_ndx = np.nan
                entry_spx = np.nan

    entries_long = pd.Series(entries_long_arr, index=df_a.index)
    exits_long = pd.Series(exits_long_arr, index=df_a.index)
    # Estrategia direccional: no se opera el spread caro (corto), solo se
    # captura la reversión tras jornadas de aversión al riesgo.
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short