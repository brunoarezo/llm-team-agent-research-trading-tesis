import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 120, "int"),
    "pull_n": (4, 20, "int"),
    "pull_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, trend_n, pull_n, pull_atr, atr_n, stop_atr):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    atr = _atr(df, atr_n)

    rolling_max = close.rolling(pull_n, min_periods=pull_n).max()
    pullback_amount = rolling_max - close
    pullback_in_atr = pullback_amount / atr

    uptrend = close > sma_trend
    pullback_qualified = pullback_in_atr >= pull_atr
    turn_confirmed = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["rolling_max"] = rolling_max
    out["pullback_amount"] = pullback_amount
    out["pullback_in_atr"] = pullback_in_atr
    out["uptrend"] = uptrend.astype(float)
    out["pullback_qualified"] = pullback_qualified.astype(float)
    out["turn_confirmed"] = turn_confirmed.astype(float)

    return out


def generate_signals(df, trend_n, pull_n, pull_atr, atr_n, stop_atr):
    close = df["close"]
    ind = indicators(df, trend_n, pull_n, pull_atr, atr_n, stop_atr)

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["rolling_max"].notna()

    uptrend = ind["uptrend"] == 1.0
    pullback_qualified = ind["pullback_qualified"] == 1.0
    turn_confirmed = ind["turn_confirmed"] == 1.0

    entries = valid & uptrend & pullback_qualified & turn_confirmed
    entries = entries.fillna(False)

    # Salidas: ruptura de tendencia, stop en ATR desde el precio de entrada, o max_hold barras.
    max_hold = 60  # ventana fija en barras (no parametrizada: control estructural de riesgo)

    trend_break = (close < ind["sma_trend"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_vals = close.values
    trend_break_vals = trend_break.values
    entries_vals = entries.values
    atr_vals = ind["atr"].values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_price = entry_price - stop_atr * entry_atr
            hit_trend_break = trend_break_vals[i]
            hit_stop = (not np.isnan(stop_price)) and (close_vals[i] < stop_price)
            hit_max_hold = bars_in_trade >= max_hold

            if hit_trend_break or hit_stop or hit_max_hold:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    return entries, exits