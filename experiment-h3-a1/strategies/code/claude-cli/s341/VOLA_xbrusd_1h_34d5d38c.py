import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_len": (3, 15, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_max": (8, 40, "int"),
    "trail_len": (2, 8, "int"),
}


def indicators(df, comp_len, comp_pct, exp_mult, hold_max, trail_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    avg_rng = rng.rolling(comp_len).mean()

    # percentil rolling de la distribución del rango medio (ventana de 500 barras)
    window = 500
    min_periods = max(comp_len * 3, 30)
    pct_threshold = avg_rng.rolling(window, min_periods=min_periods).quantile(
        comp_pct / 100.0
    )

    # rango medio de las comp_len barras PREVIAS (excluye la barra actual)
    prev_avg_rng = avg_rng.shift(1)
    prev_pct_threshold = pct_threshold.shift(1)

    is_compressed = prev_avg_rng < prev_pct_threshold

    current_rng = rng
    is_expansion = current_rng > (exp_mult * prev_avg_rng)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    prev_high_max = high.shift(1).rolling(comp_len).max()
    direction_ok = (close_position > (2.0 / 3.0)) & (close > prev_high_max)

    out = pd.DataFrame(index=df.index)
    out["avg_range"] = avg_rng
    out["prev_avg_range"] = prev_avg_rng
    out["pct_threshold"] = pct_threshold
    out["prev_pct_threshold"] = prev_pct_threshold
    out["is_compressed"] = is_compressed.astype(float)
    out["current_range"] = current_rng
    out["is_expansion"] = is_expansion.astype(float)
    out["close_position"] = close_position
    out["prev_high_max"] = prev_high_max
    out["direction_ok"] = direction_ok.astype(float)

    return out


def generate_signals(df, comp_len, comp_pct, exp_mult, hold_max, trail_len):
    ind = indicators(df, comp_len, comp_pct, exp_mult, hold_max, trail_len)
    close = df["close"]
    low = df["low"]

    setup_ok = (
        ind["is_compressed"].fillna(0).astype(bool)
        & ind["is_expansion"].fillna(0).astype(bool)
        & ind["direction_ok"].fillna(0).astype(bool)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    stop_price = np.nan
    entry_idx = -1

    close_vals = close.values
    low_vals = low.values
    setup_vals = setup_ok.values
    n = len(df)

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            trail_window_start = max(0, i - trail_len, entry_idx + 1)
            if i - 1 >= trail_window_start:
                trail_min = low_vals[trail_window_start:i].min()
            else:
                trail_min = np.nan

            exit_trail = (not np.isnan(trail_min)) and (close_vals[i] < trail_min)
            exit_stop = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)
            exit_time = bars_in_trade >= hold_max

            if exit_trail or exit_stop or exit_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                stop_price = np.nan
                entry_idx = -1
            continue

        if setup_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            stop_price = low_vals[i]
            entry_idx = i

    return entries, exits