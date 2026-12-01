import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dn": (2, 4, "int"),
    "d": (0.2, 1.5, "float"),
    "tp_atr": (0.5, 3.0, "float"),
    "hold_max": (3, 14, "int"),
}


def _atr50(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=50, min_periods=50).mean()


def indicators(df, n_dn, d, tp_atr, hold_max):
    close = df["close"]
    atr50 = _atr50(df)
    sma150 = close.rolling(window=150, min_periods=150).mean()

    # racha de cierres a la baja encadenados: cada barra de las ultimas n_dn
    # cerro por debajo de la barra inmediatamente anterior
    down_step = (close < close.shift(1)).astype(float)
    streak_dn = down_step.rolling(window=n_dn, min_periods=n_dn).sum()
    is_streak = streak_dn == n_dn

    depth = close.shift(n_dn) - close
    depth_ok = depth >= d * atr50

    regime_ok = close > sma150

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["atr50"] = atr50
    out["sma150"] = sma150
    out["streak_dn"] = streak_dn
    out["depth"] = depth
    out["depth_threshold"] = d * atr50
    out["regime_ok"] = regime_ok.astype(float)
    out["hour"] = hour
    out["is_streak"] = is_streak.astype(float)
    out["depth_ok"] = depth_ok.astype(float)
    return out


def generate_signals(df, n_dn, d, tp_atr, hold_max):
    close = df["close"]
    atr50 = _atr50(df)
    sma150 = close.rolling(window=150, min_periods=150).mean()

    down_step = (close < close.shift(1)).astype(float)
    streak_dn = down_step.rolling(window=n_dn, min_periods=n_dn).sum()
    is_streak = streak_dn == n_dn

    depth = close.shift(n_dn) - close
    depth_ok = depth >= d * atr50

    regime_ok = close > sma150

    hour = df.index.hour
    hour_ok = (hour == 12) | (hour == 16)

    entry_cond = (
        is_streak
        & depth_ok
        & regime_ok
        & hour_ok
        & atr50.notna()
        & sma150.notna()
        & depth.notna()
    )
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    atr_arr = atr50.to_numpy()
    hour_arr = df.index.hour.to_numpy()
    entry_arr = entry_cond.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for t in range(n):
        if not in_position:
            if entry_arr[t]:
                entries[t] = True
                in_position = True
                entry_price = close_arr[t]
                entry_atr = atr_arr[t]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if hour_arr[t] != 0 and not np.isnan(entry_atr):
                tp_level = entry_price + tp_atr * entry_atr
                sl_level = entry_price - 2.0 * entry_atr
                hit_tp = close_arr[t] >= tp_level
                hit_sl = close_arr[t] <= sl_level
                hit_time = bars_since_entry >= hold_max
                if hit_tp or hit_sl or hit_time:
                    exits[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits