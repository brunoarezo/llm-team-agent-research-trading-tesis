import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fijado": (14, 17, "int"),
    "k_desvio": (0.1, 2.0, "float"),
    "atr_periodo": (10, 40, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, hora_fijado, k_desvio, atr_periodo, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    bar_return = (close - open_) / open_

    is_fix_hour = (df.index.hour == hora_fijado).astype(int)
    is_fix_hour = pd.Series(is_fix_hour, index=df.index)

    atr_pct = atr / close

    fix_shock = bar_return < -(k_desvio * atr_pct)
    fix_shock = fix_shock.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["is_fix_hour"] = is_fix_hour
    out["fix_shock"] = fix_shock.astype(int)
    out["fix_open"] = open_

    return out


def generate_signals(df, hora_fijado, k_desvio, atr_periodo, hold_bars):
    ind = indicators(df, hora_fijado, k_desvio, atr_periodo, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_fix_hour = ind["is_fix_hour"].astype(bool).values
    fix_shock = ind["fix_shock"].astype(bool).values
    fix_open = ind["fix_open"].values
    close_vals = df["close"].values

    condition = is_fix_hour & fix_shock
    entry_idx_positions = np.where(condition)[0] + 1
    entry_idx_positions = entry_idx_positions[entry_idx_positions < n]

    in_position_until = -1
    for pos in entry_idx_positions:
        if pos <= in_position_until:
            continue
        entries.iloc[pos] = True

        fix_bar_open = fix_open[pos - 1]

        max_exit_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_exit_pos
        for j in range(pos, max_exit_pos + 1):
            if close_vals[j] > fix_bar_open:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True
        in_position_until = exit_pos

    return entries, exits