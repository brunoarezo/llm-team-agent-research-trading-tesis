import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 150, "int"),
    "hh_n": (5, 40, "int"),
    "pullback_pct": (0.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_n, hh_n, pullback_pct, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_n).mean()
    sma_trend_prev = sma_trend.shift(trend_n // 2)
    sma_rising = sma_trend > sma_trend_prev

    # Máximo de cierre de las hh_n barras previas (sin incluir la actual)
    rolling_hh = close.shift(1).rolling(hh_n).max()

    pullback_from_hh = (rolling_hh - close) / rolling_hh * 100.0

    close_rising = close > close.shift(1)

    primary_trend_intact = (close > sma_trend) & sma_rising

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["sma_rising"] = sma_rising.astype(float)
    out["rolling_hh"] = rolling_hh
    out["pullback_from_hh_pct"] = pullback_from_hh
    out["close_rising"] = close_rising.astype(float)
    out["primary_trend_intact"] = primary_trend_intact.astype(float)

    return out


def generate_signals(df, trend_n, hh_n, pullback_pct, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, trend_n, hh_n, pullback_pct, hold_max)

    primary_trend_intact = ind["primary_trend_intact"] > 0.5
    pullback_ok = ind["pullback_from_hh_pct"] >= pullback_pct
    close_rising = ind["close_rising"] > 0.5

    raw_entry = primary_trend_intact & pullback_ok & close_rising
    raw_entry = raw_entry.fillna(False)

    sma_trend = ind["sma_trend"]
    hh_at_entry_ref = ind["rolling_hh"]  # máximo previo a la barra de señal

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_hh = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    raw_entry_vals = raw_entry.values
    hh_ref_vals = hh_at_entry_ref.values

    for i in range(n):
        if not in_position:
            if i > 0 and raw_entry_vals[i - 1]:
                # señal generada al cierre de la barra anterior -> entra en apertura actual
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                target_hh = hh_ref_vals[i - 1]
        else:
            bars_in_trade += 1
            c = close_vals[i]
            sma = sma_vals[i]

            hit_target = (not np.isnan(target_hh)) and (c > target_hh)
            trend_broken = (not np.isnan(sma)) and (c < sma)
            time_exit = bars_in_trade >= hold_max

            if hit_target or trend_broken or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                target_hh = np.nan

    return entries, exits