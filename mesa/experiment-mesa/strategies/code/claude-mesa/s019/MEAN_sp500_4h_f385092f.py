import pandas as pd
import numpy as np

PARAM_SPACE = {
    "exc_atr": (0.4, 1.6, "float"),
    "loc_min": (0.4, 0.9, "float"),
    "hold_bars": (2, 5, "int"),
    "tgt_atr": (0.2, 2.0, "float"),
}


def _tradeable_mask(df):
    return df.index.hour != 0


def indicators(df, exc_atr, loc_min, hold_bars, tgt_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    n = len(df)
    tradeable = _tradeable_mask(df)

    # true range usando el cierre de la ultima barra operable anterior
    prev_tradeable_close = pd.Series(np.nan, index=df.index)
    last_close = np.nan
    prev_close_vals = np.empty(n)
    for i in range(n):
        prev_close_vals[i] = last_close
        if tradeable[i]:
            last_close = close.iloc[i]
    prev_tradeable_close = pd.Series(prev_close_vals, index=df.index)

    tr = pd.concat([
        high - low,
        (high - prev_tradeable_close).abs(),
        (low - prev_tradeable_close).abs(),
    ], axis=1).max(axis=1)

    # ATR(20) solo sobre barras operables, usando ventana de 20 TR de barras operables
    tr_tradeable = tr.where(tradeable)
    atr_vals = np.full(n, np.nan)
    window = []
    for i in range(n):
        if tradeable[i] and not np.isnan(tr_tradeable.iloc[i]):
            if len(window) >= 20:
                atr_vals[i] = sum(window[-20:]) / 20.0
            window.append(tr_tradeable.iloc[i])
            if len(window) >= 20 and np.isnan(atr_vals[i]):
                atr_vals[i] = sum(window[-20:]) / 20.0
    atr = pd.Series(atr_vals, index=df.index)

    rng = high - low
    lw = (np.minimum(open_, close) - low) / atr
    loc = (close - low) / rng.replace(0, np.nan)

    lw = lw.where(tradeable)
    loc = loc.where(tradeable)
    atr = atr.where(tradeable)

    out = pd.DataFrame({
        "atr": atr,
        "lw": lw,
        "loc": loc,
        "range": rng,
    }, index=df.index)
    return out


def generate_signals(df, exc_atr, loc_min, hold_bars, tgt_atr):
    ind = indicators(df, exc_atr, loc_min, hold_bars, tgt_atr)
    tradeable = _tradeable_mask(df)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    rng = ind["range"].to_numpy()
    lw = ind["lw"].to_numpy()
    loc = ind["loc"].to_numpy()
    atr = ind["atr"].to_numpy()
    tradeable_arr = tradeable.to_numpy() if hasattr(tradeable, "to_numpy") else np.asarray(tradeable)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if tradeable_arr[i]:
                target_hit = close[i] >= entry_price + tgt_atr * entry_atr
                time_up = bars_since_entry >= hold_bars
                if target_hit or time_up:
                    exits[i] = True
                    in_position = False
            continue

        if not tradeable_arr[i]:
            continue

        if np.isnan(lw[i]) or np.isnan(loc[i]) or np.isnan(atr[i]):
            continue

        if rng[i] <= 0:
            continue

        if lw[i] >= exc_atr and loc[i] >= loc_min:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr[i]
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s