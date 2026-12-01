import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "pct_vol": (0.05, 0.35, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, pct_vol, ma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    vol_n_i = int(vol_n)
    ma_n_i = int(ma_n)

    # Percentil rodante del volumen de tics de la barra actual respecto a
    # las vol_n barras previas (sin incluir la actual en la ventana de
    # comparación, solo la propia barra evaluada contra el histórico).
    vol_rank = volume.rolling(window=vol_n_i, min_periods=vol_n_i).apply(
        lambda x: (x[-1] <= x).mean(), raw=True
    )

    ma = close.rolling(window=ma_n_i, min_periods=ma_n_i).mean()

    bar_return = close.pct_change()

    below_ma_dist = (close - ma) / ma

    out = pd.DataFrame(index=df.index)
    out["vol_rank"] = vol_rank
    out["ma"] = ma
    out["bar_return"] = bar_return
    out["below_ma_dist"] = below_ma_dist
    out["pct_vol_threshold"] = pct_vol
    return out


def generate_signals(df, vol_n, pct_vol, ma_n, hold_max):
    ind = indicators(df, vol_n, pct_vol, ma_n, hold_max)

    close = df["close"]
    ma = ind["ma"]
    vol_rank = ind["vol_rank"]
    bar_return = ind["bar_return"]

    low_activity = vol_rank <= pct_vol
    below_ma = close < ma
    neg_return = bar_return < 0

    raw_entry = (low_activity & below_ma & neg_return).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max_i = int(hold_max)
    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            ma_i = ma_vals[i]
            exit_cond = False
            if not np.isnan(ma_i) and close_vals[i] > ma_i:
                exit_cond = True
            elif bars_held >= hold_max_i:
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits