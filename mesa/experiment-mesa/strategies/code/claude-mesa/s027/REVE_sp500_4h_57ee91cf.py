import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w": (4, 30, "int"),
    "er_mult": (1.0, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, w, er_mult):
    close = df["close"]
    low = df["low"]

    net_change = (close - close.shift(w)).abs()
    path_sum = close.diff().abs().rolling(window=w, min_periods=w).sum()
    er = net_change / path_sum.replace(0.0, np.nan)

    threshold = er_mult / np.sqrt(w)

    net_signed = close - close.shift(w)
    target = close.shift(w)
    level_low = low.rolling(window=w, min_periods=w).min()

    tr = _true_range(df)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["er"] = er
    out["threshold"] = threshold
    out["net_signed"] = net_signed
    out["target"] = target
    out["level_low"] = level_low
    out["atr14"] = atr14
    out["invalidation"] = level_low - 1.5 * atr14

    return out


def generate_signals(df, w, er_mult):
    close = df["close"]
    n = len(df)

    ind = indicators(df, w, er_mult)
    er = ind["er"]
    threshold = ind["threshold"]
    net_signed = ind["net_signed"]
    target = ind["target"]
    invalidation = ind["invalidation"]
    atr14 = ind["atr14"]

    is_midnight = df.index.hour == 0

    decision_ok = (
        (net_signed < 0)
        & (er >= threshold)
        & er.notna()
        & target.notna()
        & invalidation.notna()
        & atr14.notna()
        & (~is_midnight)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    decision_idx = np.flatnonzero(decision_ok.to_numpy())

    HOLD = 12

    in_position = False
    pos_entry_pos = None
    pos_target = None
    pos_invalidation = None

    # We need to scan forward bar by bar, honoring "one position at a time"
    # and the entry/exit mechanics defined on decision bars.
    decision_set = set(decision_idx.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in decision_set:
                # entry at open of next operable bar after decision bar i
                entry_pos = i + 1
                if entry_pos < n and is_midnight[entry_pos]:
                    entry_pos += 1
                if entry_pos < n:
                    entries.iloc[entry_pos] = True
                    in_position = True
                    pos_entry_pos = entry_pos
                    pos_target = target.iloc[i]
                    pos_invalidation = invalidation.iloc[i]
                    i = entry_pos
                    continue
            i += 1
            continue
        else:
            # in position: check bars from entry_pos onward for exit condition
            # evaluate close-based conditions starting from the bar after entry
            j = pos_entry_pos
            exited = False
            # scan forward bar by bar checking close triggers, cap at HOLD bars
            k = j
            bars_elapsed = 0
            while k < n:
                bars_elapsed = k - pos_entry_pos
                c = close.iloc[k]
                target_hit = c >= pos_target
                stop_hit = c <= pos_invalidation
                time_hit = bars_elapsed >= HOLD

                if target_hit or stop_hit:
                    exit_pos = k + 1
                    if exit_pos < n and is_midnight[exit_pos]:
                        exit_pos += 1
                    if exit_pos < n:
                        exits.iloc[exit_pos] = True
                        i = exit_pos
                    else:
                        i = n
                    exited = True
                    break
                elif time_hit:
                    exit_pos = k + 1
                    if exit_pos < n and is_midnight[exit_pos]:
                        exit_pos += 1
                    if exit_pos < n:
                        exits.iloc[exit_pos] = True
                        i = exit_pos
                    else:
                        i = n
                    exited = True
                    break
                k += 1

            if not exited:
                i = n

            in_position = False
            pos_entry_pos = None
            pos_target = None
            pos_invalidation = None
            continue

    return entries, exits