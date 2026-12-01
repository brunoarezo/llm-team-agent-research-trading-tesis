import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "shock_k": (1.5, 4.0, "float"),
    "ma_long": (30, 150, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_n, shock_k, ma_long, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()

    prev_close = close.shift(1)
    true_range = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    ma_long_s = close.rolling(ma_long).mean()

    shock_bar_ret = ret.shift(1)
    shock_bar_s = vol.shift(1)
    shock_flag = shock_bar_ret < (-shock_k * shock_bar_s)

    shock_tr = true_range.shift(1)
    current_tr = true_range
    stabilized = current_tr < shock_tr

    shock_close = close.shift(1)
    shock_low = low.shift(1)

    structure_ok = close > ma_long_s
    momentum_ok = close > shock_close

    out = pd.DataFrame(index=df.index)
    out["return"] = ret
    out["volatility"] = vol
    out["true_range"] = true_range
    out["ma_long"] = ma_long_s
    out["shock_flag"] = shock_flag.astype(float)
    out["stabilized"] = stabilized.astype(float)
    out["structure_ok"] = structure_ok.astype(float)
    out["momentum_ok"] = momentum_ok.astype(float)
    out["shock_close"] = shock_close
    out["shock_low"] = shock_low

    return out


def generate_signals(df, vol_n, shock_k, ma_long, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, vol_n, shock_k, ma_long, hold_max)

    shock_flag = ind["shock_flag"].fillna(0).astype(bool)
    stabilized = ind["stabilized"].fillna(0).astype(bool)
    structure_ok = ind["structure_ok"].fillna(0).astype(bool)
    momentum_ok = ind["momentum_ok"].fillna(0).astype(bool)

    entry_signal = shock_flag & stabilized & structure_ok & momentum_ok

    # Nivel de referencia: cierre previo a la barra de shock.
    # La barra de shock es la anterior (t-1); su cierre previo es el de (t-2).
    pre_shock_close = close.shift(2)
    shock_low = ind["shock_low"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    entry_signal_arr = entry_signal.to_numpy()
    pre_shock_close_arr = pre_shock_close.to_numpy()
    shock_low_arr = shock_low.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    target_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
                target_level = pre_shock_close_arr[i]
                stop_level = shock_low_arr[i]
        else:
            bars_in_trade += 1
            price = close_arr[i]

            hit_target = (not np.isnan(target_level)) and (price >= target_level)
            hit_stop = (not np.isnan(stop_level)) and (price < stop_level)
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                target_level = np.nan
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits