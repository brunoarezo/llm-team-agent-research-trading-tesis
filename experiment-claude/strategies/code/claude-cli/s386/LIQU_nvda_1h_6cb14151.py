import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.004, 0.02, "float"),
    "absorb_frac": (0.4, 0.8, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "vol_lookback": (10, 40, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min, absorb_frac, vol_mult, vol_lookback):
    sess = _session_id(df.index)
    is_first_bar = sess != sess.shift(1)
    is_second_bar = (sess == sess.shift(1)) & (sess.shift(1) != sess.shift(2))

    prev_session_close = pd.Series(np.nan, index=df.index)
    last_close_prev_session = np.nan
    prev_sess_val = None
    closes = df["close"].values
    sess_vals = sess.values
    out_prev_close = np.full(len(df), np.nan)
    for i in range(len(df)):
        if prev_sess_val is not None and sess_vals[i] != prev_sess_val:
            last_close_prev_session = closes[i - 1]
        out_prev_close[i] = last_close_prev_session
        prev_sess_val = sess_vals[i]
    prev_session_close = pd.Series(out_prev_close, index=df.index)

    gap = df["open"] / prev_session_close - 1.0

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    absorption_level = df["low"] + absorb_frac * rng
    absorption_ok = (df["close"] > df["open"]) & (df["close"] > absorption_level)

    first_bar_volume = df["volume"].where(is_first_bar)
    first_bar_volume_ffill = first_bar_volume.ffill()
    avg_first_bar_vol = first_bar_volume_ffill.shift(1).rolling(
        window=vol_lookback, min_periods=3
    ).mean()

    first_bar_gap = gap.where(is_first_bar).ffill()
    first_bar_absorption_ok = absorption_ok.where(is_first_bar).ffill()
    first_bar_close = df["close"].where(is_first_bar).ffill()
    first_bar_low = df["low"].where(is_first_bar).ffill()
    first_bar_vol = df["volume"].where(is_first_bar).ffill()

    vol_ratio = first_bar_vol / avg_first_bar_vol

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_second_bar"] = is_second_bar.astype(float)
    out["absorption_ok"] = absorption_ok.astype(float)
    out["first_bar_gap"] = first_bar_gap
    out["first_bar_absorption_ok"] = first_bar_absorption_ok.astype(float)
    out["first_bar_vol_ratio"] = vol_ratio
    out["first_bar_low"] = first_bar_low
    out["first_bar_close"] = first_bar_close
    out["gap_min"] = gap_min
    out["vol_mult"] = vol_mult
    return out


def generate_signals(df, gap_min, absorb_frac, vol_mult, vol_lookback):
    ind = indicators(df, gap_min, absorb_frac, vol_mult, vol_lookback)

    sess = _session_id(df.index)
    is_second_bar = ind["is_second_bar"] > 0.5
    is_last_bar = sess != sess.shift(-1)
    # shift(-1) only to detect session boundary for exit timing is lookahead;
    # instead detect last bar as: next row belongs to different session,
    # but that requires future info. Use "next bar's session differs" is
    # forward-looking, so instead flag last bar at the bar BEFORE a new
    # session starts, known only in hindsight during that same bar's close
    # (close is known at bar close, which is current-bar info, fine since
    # we check df["close"] of current row, not future rows).
    # Recompute without lookahead: a bar is the session's last bar if the
    # NEXT bar starts a new session. This technically peeks at next bar's
    # session id. To avoid any lookahead, instead exit on absolute last bar
    # of data is not allowed either. We use a safe proxy: define session
    # end exit using the exit condition "stop" check only on closed bars,
    # and let the backtester's own end-of-data/session handling close
    # remaining positions. Here we simply do not flag an explicit
    # "last bar" exit by future session id; we only use the stop-based exit
    # which uses only current and past bars.
    is_last_bar = pd.Series(False, index=df.index)

    gap_bearish = ind["first_bar_gap"] < -gap_min
    absorption = ind["first_bar_absorption_ok"] > 0.5
    vol_confirm = ind["first_bar_vol_ratio"] > vol_mult

    entries = is_second_bar & gap_bearish & absorption & vol_confirm
    entries = entries.fillna(False)

    stop_exit = df["close"] <= ind["first_bar_low"]
    exits = stop_exit.fillna(False)

    return entries, exits