import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dd_bars": (10, 60, "int"),
    "k_dd": (0.8, 3.5, "float"),
    "slow_ma": (50, 300, "int"),
    "hold_max": (10, 80, "int"),
    "stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, dd_bars, k_dd, slow_ma, hold_max, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = (high - low)
    atr = tr.rolling(100, min_periods=100).mean()

    # Maximo de cierre de las ultimas dd_bars barras, SIN incluir la barra actual
    # (usamos close.shift(1) para no mirar la barra en formacion ni la propia barra de cierre)
    roll_max_close = close.shift(1).rolling(dd_bars, min_periods=dd_bars).max()

    # Caida normalizada por atr desde ese maximo hasta el cierre previo
    drawdown_norm = (roll_max_close - close.shift(1)) / atr

    ma_slow = close.rolling(slow_ma, min_periods=slow_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["roll_max_close"] = roll_max_close
    out["drawdown_norm"] = drawdown_norm
    out["ma_slow"] = ma_slow
    out["trend_ok"] = close > ma_slow
    out["bull_bar"] = close > df["open"]
    return out


def generate_signals(df, dd_bars, k_dd, slow_ma, hold_max, stop_mult):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, dd_bars, k_dd, slow_ma, hold_max, stop_mult)
    atr = ind["atr"]
    roll_max_close = ind["roll_max_close"]
    drawdown_norm = ind["drawdown_norm"]
    trend_ok = ind["trend_ok"]
    bull_bar = close > open_

    valid = atr.notna() & roll_max_close.notna() & drawdown_norm.notna() & trend_ok.notna()

    entries_raw = valid & (drawdown_norm >= k_dd) & trend_ok & bull_bar

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    target_level = np.nan
    entry_atr = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values
    roll_max_vals = roll_max_close.values
    atr_vals = atr.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                target_level = roll_max_vals[i]
                entry_atr = atr_vals[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            price = close_vals[i]

            hit_target = (not np.isnan(target_level)) and (price >= target_level)
            hit_stop = (not np.isnan(entry_atr)) and (
                price <= entry_price - stop_mult * entry_atr
            )
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                target_level = np.nan
                entry_atr = np.nan

    return entries, exits