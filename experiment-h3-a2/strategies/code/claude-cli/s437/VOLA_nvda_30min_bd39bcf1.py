import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 60, "int"),
    "range_mult": (1.2, 4.0, "float"),
    "close_pos": (0.1, 0.6, "float"),
    "hold_bars": (2, 25, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, atr_window, range_mult, close_pos, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()
    # ATR referenced to the PREVIOUS bar's ATR to avoid using current bar's
    # own true range inside its own ATR baseline.
    atr_prev = atr.shift(1)

    rng = df["high"] - df["low"]
    rng_safe = rng.replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / rng_safe

    shock_ratio = tr / atr_prev
    is_shock = (shock_ratio >= range_mult) & (close_position <= close_pos)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prev"] = atr_prev
    out["close_position"] = close_position
    out["shock_ratio"] = shock_ratio
    out["is_shock"] = is_shock.astype(float)
    out["shock_high"] = df["high"].where(is_shock)
    out["shock_low"] = df["low"].where(is_shock)
    return out


def generate_signals(df, atr_window, range_mult, close_pos, hold_bars):
    ind = indicators(df, atr_window, range_mult, close_pos, hold_bars)
    n = len(df)

    is_shock = ind["is_shock"].fillna(0).astype(bool).to_numpy()
    shock_high = ind["shock_high"].to_numpy()
    shock_low = ind["shock_low"].to_numpy()
    atr_prev = ind["atr_prev"].to_numpy()
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    target_level = np.nan  # shock bar high: early exit trigger

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            # Early exit: close exceeds the shock bar's high -> premium collected
            if not np.isnan(target_level) and close[i] > target_level:
                exit_now = True

            # Protective stop: intrabar breach of shock_low - 0.5*ATR
            if not exit_now and not np.isnan(stop_level) and low[i] <= stop_level:
                exit_now = True

            # Fixed horizon exit
            if not exit_now and bars_held >= hold_bars:
                exit_now = True

            # Last available bar safety close (end of data)
            if not exit_now and i == n - 1:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                target_level = np.nan
            continue

        # Not in position: check if the PREVIOUS bar was a shock bar -> enter now
        if i > 0 and is_shock[i - 1]:
            entries[i] = True
            in_position = True
            entry_idx = i
            a_prev = atr_prev[i - 1]
            s_low = shock_low[i - 1]
            s_high = shock_high[i - 1]
            stop_level = s_low - 0.5 * a_prev if not np.isnan(a_prev) else np.nan
            target_level = s_high

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits