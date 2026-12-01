import pandas as pd
import numpy as np

PARAM_SPACE = {
    "min_gap": (0.1, 2.0, "float"),
    "atr_len": (5, 30, "int"),
    "hold_bars": (2, 20, "int"),
    "target_atr": (0.2, 2.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _daily_context(df, atr_len):
    day_key = df.index.normalize()

    grp = df.groupby(day_key)
    daily_open = grp["open"].first()
    daily_high = grp["high"].max()
    daily_low = grp["low"].min()
    daily_close = grp["close"].last()

    prev_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR conocido ANTES de que abra la sesion actual: se usa el TR de dias
    # pasados (shift(1) evita usar el rango del propio dia, aun no cerrado).
    atr_daily = tr.rolling(int(atr_len), min_periods=1).mean().shift(1)

    gap_points = daily_open - prev_close
    gap_norm = gap_points / atr_daily

    day_index = pd.Index(day_key)
    atr_exp = atr_daily.reindex(day_index).to_numpy()
    gap_points_exp = gap_points.reindex(day_index).to_numpy()
    gap_norm_exp = gap_norm.reindex(day_index).to_numpy()

    first_bar_mask = ~pd.Index(day_key).duplicated(keep="first")

    return atr_exp, gap_points_exp, gap_norm_exp, first_bar_mask


def indicators(df, min_gap, atr_len, hold_bars, target_atr, stop_atr):
    atr_exp, gap_points_exp, gap_norm_exp, first_bar_mask = _daily_context(
        df, atr_len
    )

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    rng = high - low

    with np.errstate(divide="ignore", invalid="ignore"):
        close_position = np.where(rng > 0, (close - low) / rng, 0.5)

    out = pd.DataFrame(
        {
            "atr": atr_exp,
            "gap_points": gap_points_exp,
            "gap_norm": gap_norm_exp,
            "close_position": close_position,
            "is_first_bar": first_bar_mask.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, min_gap, atr_len, hold_bars, target_atr, stop_atr):
    ind = indicators(df, min_gap, atr_len, hold_bars, target_atr, stop_atr)

    atr = ind["atr"].to_numpy()
    gap_norm = ind["gap_norm"].to_numpy()
    close_position = ind["close_position"].to_numpy()
    is_first_bar = ind["is_first_bar"].to_numpy() > 0.5

    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    gap_signal = np.nan_to_num(gap_norm, nan=0.0) < -float(min_gap)
    bullish_confirm = (close > open_) | (close_position >= (2.0 / 3.0))
    valid_atr = ~np.isnan(atr) & (atr > 0)

    entry_condition = is_first_bar & gap_signal & bullish_confirm & valid_atr
    entries[entry_condition] = True

    hold_bars_i = int(round(hold_bars))
    entry_idx = np.where(entry_condition)[0]

    for i in entry_idx:
        entry_price = close[i]
        atr_i = atr[i]
        target_price = entry_price + float(target_atr) * atr_i
        stop_price = entry_price - float(stop_atr) * atr_i

        last_j = min(i + hold_bars_i, n - 1)
        exit_j = last_j
        for j in range(i + 1, last_j + 1):
            if high[j] >= target_price or low[j] <= stop_price:
                exit_j = j
                break
        exits[exit_j] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s