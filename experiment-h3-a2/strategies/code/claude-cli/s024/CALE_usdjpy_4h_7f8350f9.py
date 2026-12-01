import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "q": (0.5, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "horizon": (1, 2, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n_vol, q, n_ma, horizon, atr_mult):
    close = df["close"]

    daily_ret = close.pct_change()
    daily_vol = daily_ret.rolling(n_vol, min_periods=n_vol).std()

    friday_mask = df.index.dayofweek == 4
    monday_mask = df.index.dayofweek == 0

    friday_ret = daily_ret.where(friday_mask)
    friday_ret_ffill = friday_ret.ffill()

    friday_vol = daily_vol.where(friday_mask).ffill()

    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    atr = _atr(df, 14)

    out = pd.DataFrame(index=df.index)
    out["friday_ret"] = friday_ret_ffill
    out["friday_vol_ref"] = friday_vol
    out["ma"] = ma
    out["atr"] = atr
    out["is_monday"] = monday_mask
    return out


def generate_signals(df, n_vol, q, n_ma, horizon, atr_mult):
    ind = indicators(df, n_vol, q, n_ma, horizon, atr_mult)
    close = df["close"]

    is_monday = pd.Series(ind["is_monday"].to_numpy(), index=df.index)
    weak_friday = (ind["friday_ret"] <= -q * ind["friday_vol_ref"])
    below_ma = close < ind["ma"]

    valid = ind["friday_ret"].notna() & ind["friday_vol_ref"].notna() & ind["ma"].notna() & ind["atr"].notna()

    entries = (is_monday & weak_friday & below_ma & valid).fillna(False)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    exit_dow = 1 if horizon == 1 else 2
    is_exit_day = (dow == exit_dow)

    entries_np = entries.to_numpy()
    close_np = close.to_numpy()
    atr_np = ind["atr"].to_numpy()
    is_exit_day_np = is_exit_day.to_numpy()

    n = len(df)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            price = close_np[i]
            take_profit = entry_price + atr_mult * entry_atr
            stop_loss = entry_price - atr_mult * entry_atr

            hit_tp = price >= take_profit
            hit_sl = price <= stop_loss
            hit_time = is_exit_day_np[i]

            if hit_tp or hit_sl or hit_time:
                exits[i] = True
                in_position = False

        if entries_np[i] and not in_position:
            in_position = True
            entry_price = close_np[i]
            entry_atr = atr_np[i] if not np.isnan(atr_np[i]) else 0.0

    exits_series = pd.Series(exits, index=df.index)
    return entries, exits_series