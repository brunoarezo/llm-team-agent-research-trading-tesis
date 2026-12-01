import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "n_shock": (3, 20, "int"),
    "k_shock": (0.5, 4.0, "float"),
    "dia_entrada": (1, 2, "int"),
    "hold_bars": (2, 24, "int"),
}


def _weekday_series(index):
    return pd.Series(index.dayofweek, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_media, n_shock, k_shock, dia_entrada, hold_bars):
    close = df["close"]

    sma = close.shift(1).rolling(window=n_media, min_periods=n_media).mean()

    tr = _true_range(df)
    atr = tr.shift(1).rolling(window=n_media, min_periods=n_media).mean()

    shock_return = (close.shift(1) / close.shift(1 + n_shock)) - 1.0

    weekday = _weekday_series(df.index).reindex(df.index)

    prev_close_above_sma = close.shift(1) > sma
    shock_threshold = -k_shock * (atr / close.shift(1))
    shock_ok = shock_return > shock_threshold

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "shock_return": shock_return,
            "shock_threshold": shock_threshold,
            "weekday": weekday,
            "prev_close_above_sma": prev_close_above_sma.astype(float),
            "shock_ok": shock_ok.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_media, n_shock, k_shock, dia_entrada, hold_bars):
    ind = indicators(df, n_media, n_shock, k_shock, dia_entrada, hold_bars)

    weekday = ind["weekday"]
    is_entry_day = weekday == dia_entrada

    condicion_media = ind["prev_close_above_sma"].fillna(0).astype(bool)
    condicion_shock = ind["shock_ok"].fillna(0).astype(bool)

    valid_data = ind["sma"].notna() & ind["atr"].notna() & ind["shock_return"].notna()

    entries = is_entry_day & condicion_media & condicion_shock & valid_data
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_mask = np.zeros(n, dtype=bool)

    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exit_mask[exit_pos] = True
        else:
            exit_mask[n - 1] = True

    exits = pd.Series(exit_mask, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits