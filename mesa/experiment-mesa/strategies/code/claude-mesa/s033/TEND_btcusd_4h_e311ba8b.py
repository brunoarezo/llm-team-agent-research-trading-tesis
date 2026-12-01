import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (8, 30, "int"),
    "sl_max": (0.35, 0.80, "float"),
    "mag_mult": (0.8, 2.4, "float"),
    "target_mult": (1.0, 3.0, "float"),
    "stop_mult": (1.5, 4.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, n, sl_max, mag_mult, target_mult, stop_mult):
    tr = _true_range(df)
    atr20 = tr.rolling(20, min_periods=20).mean()

    log_tr = np.log(tr.where(tr > 0))

    def _valid_std(window):
        w = window.dropna()
        if len(w) < 8:
            return np.nan
        return w.std(ddof=1)

    sl = log_tr.rolling(n, min_periods=n).apply(_valid_std, raw=False)

    close_n_ago = df["close"].shift(n)
    net_move = df["close"] - close_n_ago

    magnitude_ok = net_move >= (mag_mult * atr20)
    texture_ok = sl <= sl_max

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr20"] = atr20
    out["log_tr"] = log_tr
    out["sl"] = sl
    out["net_move"] = net_move
    out["magnitude_ok"] = magnitude_ok.astype(float)
    out["texture_ok"] = texture_ok.astype(float)

    return out


def generate_signals(df, n, sl_max, mag_mult, target_mult, stop_mult):
    ind = indicators(df, n, sl_max, mag_mult, target_mult, stop_mult)

    atr20 = ind["atr20"]
    sl = ind["sl"]
    net_move = ind["net_move"]

    raw_signal = (net_move >= mag_mult * atr20) & (sl <= sl_max) & atr20.notna() & sl.notna()

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    holding_period = 17

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    close = df["close"].values
    atr_vals = atr20.values
    raw_vals = raw_signal.values

    i = 0
    while i < n_bars:
        if not in_position:
            if raw_vals[i] and not np.isnan(atr_vals[i]):
                entry_exec_idx = i + 1
                if entry_exec_idx < n_bars:
                    entries.iloc[entry_exec_idx] = True
                    in_position = True
                    entry_idx = entry_exec_idx
                    entry_price = close[entry_exec_idx]
                    entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_mult * entry_atr
            target_level = entry_price + target_mult * entry_atr

            hit_stop = close[i] <= stop_level
            hit_target = close[i] >= target_level
            hit_time = bars_held >= holding_period

            if hit_stop or hit_target or hit_time:
                exit_exec_idx = i + 1
                if exit_exec_idx < n_bars:
                    exits.iloc[exit_exec_idx] = True
                    in_position = False
                    entry_idx = -1
                    entry_price = np.nan
                    entry_atr = np.nan
                else:
                    in_position = False
        i += 1

    return entries, exits