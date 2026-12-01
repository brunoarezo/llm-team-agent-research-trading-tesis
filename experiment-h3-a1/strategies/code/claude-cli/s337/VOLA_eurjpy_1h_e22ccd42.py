import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_bars": (3, 12, "int"),
    "comp_look": (30, 120, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "don_bars": (10, 60, "int"),
    "vol_mult": (1.1, 2.5, "float"),
}


def indicators(df, comp_bars, comp_look, comp_pct, don_bars, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr1 = tr.rolling(comp_bars, min_periods=comp_bars).mean()

    comp_look_eff = max(comp_look, comp_bars)
    rank = atr1.rolling(comp_look_eff, min_periods=comp_look_eff).apply(
        lambda x: (x[-1] <= x).sum() / len(x) * 100.0, raw=True
    )

    donchian_high = high.shift(1).rolling(don_bars, min_periods=don_bars).max()

    vol_avg = volume.rolling(comp_bars, min_periods=comp_bars).mean().shift(1)
    vol_ratio = volume / vol_avg

    atr_full = tr.rolling(comp_bars, min_periods=comp_bars).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr1
    out["compression_rank_pct"] = rank
    out["donchian_high"] = donchian_high
    out["volume_ratio"] = vol_ratio
    out["atr_full"] = atr_full
    return out


def generate_signals(df, comp_bars, comp_look, comp_pct, don_bars, vol_mult):
    ind = indicators(df, comp_bars, comp_look, comp_pct, don_bars, vol_mult)
    close = df["close"]

    was_compressed = ind["compression_rank_pct"] <= comp_pct
    breakout = close > ind["donchian_high"]
    vol_expansion = ind["volume_ratio"] >= vol_mult

    entries = (was_compressed & breakout & vol_expansion).fillna(False)

    atr = ind["atr_full"]
    breakout_level = ind["donchian_high"]

    hold_max = don_bars * 2

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()
    breakout_arr = breakout_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    running_max = -np.inf
    entry_breakout_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_pos:
            bars_in_trade += 1
            if close_arr[i] > running_max:
                running_max = close_arr[i]

            cur_atr = atr_arr[i]
            exit_now = False

            if not np.isnan(cur_atr):
                trail_stop = running_max - 2.0 * cur_atr
                if close_arr[i] < trail_stop:
                    exit_now = True

                struct_stop = entry_breakout_level - cur_atr
                if close_arr[i] < struct_stop:
                    exit_now = True

            if bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_pos = False
                entry_idx = -1
                running_max = -np.inf
                entry_breakout_level = np.nan
                bars_in_trade = 0

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            running_max = close_arr[i]
            entry_breakout_level = breakout_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits