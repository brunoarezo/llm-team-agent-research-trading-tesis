import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 300, "int"),
    "gap_min_atr": (0.05, 0.6, "float"),
    "gap_max_atr": (0.8, 4.0, "float"),
    "hold_bars": (2, 6, "int"),
    "atr_period": (5, 30, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, ma_n, gap_min_atr, gap_max_atr, hold_bars, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess = _session_id(df.index)
    is_first_bar = sess.ne(sess.shift(1))

    prev_close = close.shift(1)
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    last_close_prev_session = close.where(is_first_bar.shift(-1).fillna(False).infer_objects(copy=False))
    # Build last close of previous session using groupby shift, causal.
    sess_df = pd.DataFrame({"sess": sess, "close": close, "atr": atr})
    session_last_close = sess_df.groupby("sess")["close"].transform("last")
    session_last_atr = sess_df.groupby("sess")["atr"].transform("last")
    prev_session_last_close = session_last_close.groupby(sess).transform(lambda x: x.iloc[0]).shift(1)
    # The above transform-by-group approach is unreliable across group boundaries;
    # compute properly via explicit per-session aggregation aligned to each bar's prior session.

    # Proper causal construction:
    unique_sessions = sess.drop_duplicates().tolist()
    sess_last_close_map = sess_df.groupby("sess")["close"].last()
    sess_last_atr_map = sess_df.groupby("sess")["atr"].last()
    sess_order = {s: i for i, s in enumerate(sess_last_close_map.index)}
    prev_sess_last_close = sess.map(lambda s: sess_last_close_map.iloc[sess_order[s] - 1] if sess_order[s] > 0 else np.nan)
    prev_sess_last_atr = sess.map(lambda s: sess_last_atr_map.iloc[sess_order[s] - 1] if sess_order[s] > 0 else np.nan)

    gap = open_ / prev_sess_last_close - 1.0
    atr_rel = prev_sess_last_atr / prev_sess_last_close

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr_rel"] = atr_rel
    out["gap_atr_units"] = gap / atr_rel.replace(0, np.nan)
    out["sma"] = sma
    out["is_first_bar"] = is_first_bar.astype(bool)
    out["close_above_sma"] = close > sma
    out["first_bar_bullish"] = close > open_
    out["bars_since_entry_eligible"] = 0  # placeholder, not used for lookahead
    return out


def generate_signals(df, ma_n, gap_min_atr, gap_max_atr, hold_bars, atr_period):
    ind = indicators(df, ma_n, gap_min_atr, gap_max_atr, hold_bars, atr_period)
    close = df["close"]

    gap_units = ind["gap_atr_units"]
    is_first_bar = ind["is_first_bar"]
    above_sma = ind["close_above_sma"]
    bullish_first_bar = ind["first_bar_bullish"]

    entry_cond = (
        is_first_bar
        & (gap_units > gap_min_atr)
        & (gap_units < gap_max_atr)
        & above_sma
        & bullish_first_bar
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    close_vals = close.values
    sma_vals = ind["sma"].values
    entry_vals = entry_cond.values

    for i in range(n):
        if in_position:
            bars_held += 1
            regime_broken = not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            if bars_held >= hold_bars or regime_broken:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
            continue

        if entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0

    return entries, exits