import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (15, 150, "int"),
    "vol_pct": (20, 80, "float"),
    "exit_vol_pct": (60, 99, "float"),
    "hold_bars": (4, 60, "int"),
    "mom_len": (5, 90, "int"),
}


def indicators(df, vol_lookback, vol_pct, exit_vol_pct, hold_bars, mom_len):
    vol_lookback = int(vol_lookback)
    hold_bars = int(hold_bars)
    mom_len = int(mom_len)

    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    min_periods = max(vol_lookback * 2, 20)

    def _pct_rank(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        return 100.0 * np.sum(valid <= last) / valid.size

    vol_percentile = realized_vol.expanding(min_periods=min_periods).apply(
        _pct_rank, raw=True
    )

    mom = close - close.shift(mom_len)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["momentum"] = mom
    return out


def generate_signals(df, vol_lookback, vol_pct, exit_vol_pct, hold_bars, mom_len):
    vol_lookback = int(vol_lookback)
    hold_bars = int(hold_bars)
    mom_len = int(mom_len)

    ind = indicators(
        df,
        vol_lookback=vol_lookback,
        vol_pct=vol_pct,
        exit_vol_pct=exit_vol_pct,
        hold_bars=hold_bars,
        mom_len=mom_len,
    )

    close = df["close"]
    vol_percentile = ind["vol_percentile"]
    momentum = ind["momentum"]

    valid = vol_percentile.notna() & momentum.notna()

    entries = valid & (vol_percentile < vol_pct) & (momentum > 0)
    entries = entries.fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), idx_arr, -1)

    last_entry_pos = pd.Series(entry_positions, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = idx_arr - last_entry_pos.to_numpy()

    hold_exit = pd.Series(bars_since_entry >= hold_bars, index=df.index)
    hold_exit = hold_exit & last_entry_pos.notna()

    vol_exit = valid & (vol_percentile > exit_vol_pct)
    vol_exit = vol_exit.fillna(False)

    mom_exit = valid & (momentum < 0)
    mom_exit = mom_exit.fillna(False)

    exits = (hold_exit | vol_exit | mom_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits