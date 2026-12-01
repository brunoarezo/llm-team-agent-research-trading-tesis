import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_in": (16, 20, "int"),
    "h_out": (8, 14, "int"),
    "n_lookback": (12, 36, "int"),
    "umbral_crash": (0.04, 0.15, "float"),
    "s_stop": (0.03, 0.10, "float"),
}


def indicators(df, h_in, h_out, n_lookback, umbral_crash, s_stop):
    close = df["close"]

    ret_lookback = close.pct_change(n_lookback)

    idx = df.index
    is_friday = idx.dayofweek == 4
    is_monday = idx.dayofweek == 0
    hour = idx.hour

    entry_window = is_friday & (hour == h_in)
    exit_window = is_monday & (hour == h_out)

    out = pd.DataFrame(index=df.index)
    out["ret_lookback"] = ret_lookback
    out["entry_window"] = entry_window
    out["exit_window"] = exit_window
    out["not_crash"] = ret_lookback > -umbral_crash
    return out


def generate_signals(df, h_in, h_out, n_lookback, umbral_crash, s_stop):
    close = df["close"]
    ind = indicators(df, h_in, h_out, n_lookback, umbral_crash, s_stop)

    entries = ind["entry_window"] & ind["not_crash"]
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    entry_vals = entries.values
    exit_window_vals = ind["exit_window"].values
    close_vals = close.values

    for i in range(n):
        if in_position:
            # salida forzosa por caida bajo el stop
            if close_vals[i] < entry_price * (1.0 - s_stop):
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                continue
            # salida programada lunes h_out
            if exit_window_vals[i]:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                continue

        if (not in_position) and entry_vals[i]:
            in_position = True
            entry_price = close_vals[i]

    return entries, exits