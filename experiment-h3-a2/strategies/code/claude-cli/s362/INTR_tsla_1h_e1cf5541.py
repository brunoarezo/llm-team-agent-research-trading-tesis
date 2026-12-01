import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_k": (0.1, 1.5, "float"),
    "atr_len": (5, 40, "int"),
    "loc_min": (0.1, 0.6, "float"),
    "regime_len": (10, 60, "int"),
    "stop_k": (0.1, 1.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _first_bar_mask(session):
    return session.ne(session.shift(1)).fillna(True)


def indicators(df, gap_k, atr_len, loc_min, regime_len, stop_k):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    session = _session_id(df.index)
    is_first = _first_bar_mask(session)

    prev_close_bar = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close_bar).abs(),
        (low - prev_close_bar).abs(),
    ], axis=1).max(axis=1)
    atr_pct = (tr / close).rolling(atr_len, min_periods=atr_len).mean()
    atr_pct_prev = atr_pct.shift(1)

    sma_regime = close.rolling(regime_len, min_periods=regime_len).mean()
    sma_regime_prev = sma_regime.shift(1)

    day_prev_close = close.where(is_first.shift(-1).fillna(False).infer_objects(copy=False))
    prev_day_close = pd.Series(np.nan, index=df.index)
    last_close_val = np.nan
    last_session = None
    sessions = session.values
    closes = close.values
    for i in range(len(df)):
        if last_session is not None and sessions[i] != last_session:
            prev_day_close.iloc[i] = last_close_val
        last_close_val = closes[i]
        last_session = sessions[i]
    prev_day_close = prev_day_close.replace(0, np.nan)
    prev_day_close = prev_day_close.where(is_first)
    prev_day_close = prev_day_close.ffill()
    prev_day_close = prev_day_close.where(is_first)

    gap = open_ / prev_day_close - 1

    rng = (high - low)
    eps = 1e-12
    loc = (close - low) / (rng + eps)

    gap_threshold = -gap_k * atr_pct_prev

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first
    out["prev_day_close"] = prev_day_close
    out["atr_pct_prev"] = atr_pct_prev
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["bar_loc"] = loc
    out["sma_regime_prev"] = sma_regime_prev
    out["regime_ok"] = prev_day_close > sma_regime_prev
    out["gap_down_ok"] = gap < gap_threshold
    out["absorption_ok"] = loc > loc_min
    out["stop_level"] = low - stop_k * rng
    out["session"] = session

    return out


def generate_signals(df, gap_k, atr_len, loc_min, regime_len, stop_k):
    close = df["close"]
    ind = indicators(df, gap_k, atr_len, loc_min, regime_len, stop_k)

    is_first = ind["is_first_bar"]
    setup_ok = (
        is_first
        & ind["gap_down_ok"]
        & ind["absorption_ok"]
        & ind["regime_ok"]
        & ind["gap"].notna()
        & ind["atr_pct_prev"].notna()
        & ind["sma_regime_prev"].notna()
    )

    entries = setup_ok.copy()
    exits = pd.Series(False, index=df.index)

    session = ind["session"]
    n = len(df)
    sessions_arr = session.values
    close_arr = close.values
    stop_arr = ind["stop_level"].values
    prev_close_arr = ind["prev_day_close"].values
    is_first_arr = is_first.values
    entry_idx = np.where(setup_ok.values)[0]

    for i in entry_idx:
        entry_session = sessions_arr[i]
        # bars remaining in this session (including entry bar), counted from i
        j = i
        bars_in_session = 0
        while j < n and sessions_arr[j] == entry_session:
            bars_in_session += 1
            j += 1
        hold_max = bars_in_session  # at most remaining bars of the session +1, bounded

        pc = prev_close_arr[i]
        stop_level = stop_arr[i]

        exit_found = False
        for k in range(1, hold_max + 1):
            idx = i + k
            if idx >= n:
                break
            c = close_arr[idx]
            if c >= pc:
                exits.iloc[idx] = True
                exit_found = True
                break
            if c < stop_level:
                exits.iloc[idx] = True
                exit_found = True
                break
            if k == hold_max:
                exits.iloc[idx] = True
                exit_found = True
                break
        if not exit_found and i + 1 < n:
            exits.iloc[min(i + hold_max, n - 1)] = True

    return entries, exits