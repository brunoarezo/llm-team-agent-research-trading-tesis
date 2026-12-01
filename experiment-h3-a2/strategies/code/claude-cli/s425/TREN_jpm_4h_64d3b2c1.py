import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "gap_min_atr": (0.1, 0.8, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_period": (5, 30, "int"),
}


def _session_first_bar_mask(df):
    # Primera barra de cada día (sesión) dentro de un timeframe intradía.
    day = pd.Series(df.index.date, index=df.index)
    return day != day.shift(1)


def _prev_session_close(df, first_bar):
    # Cierre de la última barra de la sesión anterior, propagado hacia adelante
    # y alineado solo en las barras que son "primera barra del día".
    day = pd.Series(df.index.date, index=df.index)
    last_close_of_day = df["close"].where(day != day.shift(-1))
    prev_close = last_close_of_day.ffill().shift(1)
    return prev_close


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, ma_n, gap_min_atr, hold_bars, atr_period):
    first_bar = _session_first_bar_mask(df)
    prev_close = _prev_session_close(df, first_bar)

    gap = df["open"] / prev_close - 1.0
    gap = gap.where(first_bar)

    atr = _atr(df, atr_period)
    atr_prev = atr.shift(1)
    atr_pct_prev = atr_prev / df["close"].shift(1)

    gap_threshold = gap_min_atr * atr_pct_prev

    sma = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr"] = atr
    out["atr_pct_prev"] = atr_pct_prev
    out["gap_threshold"] = gap_threshold
    out["sma"] = sma
    out["is_first_bar"] = first_bar
    out["above_sma"] = df["close"] > sma
    out["session_not_reverted"] = df["close"] > df["open"]
    return out


def generate_signals(df, ma_n, gap_min_atr, hold_bars, atr_period):
    ind = indicators(df, ma_n, gap_min_atr, hold_bars, atr_period)

    gap_ok = ind["gap"] > ind["gap_threshold"]
    entry_cond = (
        ind["is_first_bar"]
        & gap_ok.fillna(False)
        & ind["above_sma"].fillna(False)
        & ind["session_not_reverted"].fillna(False)
    )

    entries = entry_cond.fillna(False)
    entries = entries.reindex(df.index, fill_value=False)

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())
    above_sma = ind["above_sma"].fillna(False).to_numpy()

    in_position = False
    position_exit_target = -1
    for i in range(n):
        if in_position:
            trend_broken = not above_sma[i]
            time_exit = i >= position_exit_target
            if trend_broken or time_exit:
                exit_arr[i] = True
                in_position = False

        if entries.iloc[i] and not in_position:
            in_position = True
            position_exit_target = i + hold_bars
            if position_exit_target >= n:
                position_exit_target = n - 1

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits