import numpy as np
import pandas as pd

PARAM_SPACE = {
    "prior_days": (1, 5, "int"),
    "min_gap_atr": (0.0, 1.0, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_stop_mult": (1.0, 3.0, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _calc(df, prior_days):
    day = pd.Series(df.index.normalize(), index=df.index)

    # primera barra de cada día calendario (apertura de la sesión europea)
    is_first_bar = day.ne(day.shift(1))
    is_first_bar.iloc[0] = True

    # ATR calculado solo con barras cerradas ANTERIORES a la barra actual
    atr14 = _atr(df, 14)
    atr_prev = atr14.shift(1)

    prev_close = df["close"].shift(1)
    gap_atr = (df["open"] - prev_close) / atr_prev

    # máximo de los high diarios de los 'prior_days' días COMPLETOS anteriores
    daily_high = df["high"].groupby(day).max()
    prior_high_thresh_daily = daily_high.rolling(prior_days).max().shift(1)
    prior_high_thresh = day.map(prior_high_thresh_daily)

    return day, is_first_bar, atr_prev, gap_atr, prior_high_thresh


def indicators(df, prior_days, min_gap_atr, hold_bars, atr_stop_mult):
    day, is_first_bar, atr_prev, gap_atr, prior_high_thresh = _calc(df, prior_days)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["atr_prev"] = atr_prev
    out["gap_atr"] = gap_atr
    out["prior_high_thresh"] = prior_high_thresh
    out["close_minus_thresh"] = df["close"] - prior_high_thresh
    out["close_minus_open"] = df["close"] - df["open"]
    return out


def generate_signals(df, prior_days, min_gap_atr, hold_bars, atr_stop_mult):
    day, is_first_bar, atr_prev, gap_atr, prior_high_thresh = _calc(df, prior_days)

    entry_cond = (
        is_first_bar
        & (df["close"] > prior_high_thresh)
        & (df["close"] > df["open"])
        & (gap_atr >= min_gap_atr)
        & atr_prev.notna()
        & prior_high_thresh.notna()
        & gap_atr.notna()
    )

    n = len(df)
    close = df["close"].to_numpy()
    day_vals = day.to_numpy()
    atr_prev_vals = atr_prev.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_idx_list = np.where(entry_cond.to_numpy())[0]

    for i in entry_idx_list:
        if i >= n - 1:
            continue  # sin barras futuras disponibles para salir

        entries[i] = True
        entry_price = close[i]
        stop_level = entry_price - atr_stop_mult * atr_prev_vals[i]
        session_day = day_vals[i]

        # último índice de la misma sesión (mismo día calendario)
        k = i
        while k + 1 < n and day_vals[k + 1] == session_day:
            k += 1
        session_last_idx = k

        horizon_idx = min(i + hold_bars, session_last_idx)
        if horizon_idx <= i:
            horizon_idx = min(i + 1, n - 1)

        exit_i = horizon_idx
        for j in range(i + 1, horizon_idx + 1):
            if close[j] <= stop_level:
                exit_i = j
                break

        exits[exit_i] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits