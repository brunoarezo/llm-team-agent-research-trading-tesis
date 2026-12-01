import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "lookback": (3, 20, "int"),
    "pull_atr": (0.2, 2.5, "float"),
    "atr_n": (7, 28, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_n, lookback, pull_atr, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ma_slow = close.rolling(trend_n).mean()
    ma_slow_prev = ma_slow.shift(trend_n)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    # Máximo de las 'lookback' barras PREVIAS (excluye la barra actual)
    prior_high_max = high.shift(1).rolling(lookback).max()

    pullback_depth = prior_high_max - close
    pullback_threshold = pull_atr * atr

    trend_up = close > ma_slow
    ma_rising = ma_slow > ma_slow_prev
    shallow_pullback = (pullback_depth > 0) & (pullback_depth < pullback_threshold)
    bullish_close = close > open_

    out = pd.DataFrame(index=df.index)
    out["ma_slow"] = ma_slow
    out["ma_slow_prev"] = ma_slow_prev
    out["atr"] = atr
    out["prior_high_max"] = prior_high_max
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    out["trend_up"] = trend_up.astype(float)
    out["ma_rising"] = ma_rising.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["bullish_close"] = bullish_close.astype(float)

    return out


def generate_signals(df, trend_n, lookback, pull_atr, atr_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, trend_n, lookback, pull_atr, atr_n, hold_max)

    ma_slow = ind["ma_slow"]
    ma_slow_prev = ind["ma_slow_prev"]
    prior_high_max = ind["prior_high_max"]
    pullback_depth = ind["pullback_depth"]
    pullback_threshold = ind["pullback_threshold"]

    trend_up = close > ma_slow
    ma_rising = ma_slow > ma_slow_prev
    shallow_pullback = (pullback_depth > 0) & (pullback_depth < pullback_threshold)
    bullish_close = close > open_

    entry_cond = (
        trend_up
        & ma_rising
        & shallow_pullback
        & bullish_close
        & ma_slow.notna()
        & ma_slow_prev.notna()
        & prior_high_max.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()
    high_arr = high.to_numpy()
    ma_slow_arr = ma_slow.to_numpy()
    prior_high_max_arr = prior_high_max.to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    in_position = False
    entry_idx = -1
    target_level = np.nan
    target_hit_idx = -1  # barra en la que se superó el objetivo por primera vez

    for t in range(n):
        if not in_position:
            if entry_cond_arr[t]:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                target_level = prior_high_max_arr[t]
                target_hit_idx = -1
        else:
            bars_held = t - entry_idx

            # (a) tendencia rota
            trend_broken = close_arr[t] < ma_slow_arr[t]

            # (b) objetivo de continuación: close supera el máximo previo objetivo,
            # confirmado durante hold_min barras (usamos un mínimo fijo de 1,
            # y requerimos que el precio se mantenga por encima 'hold_min' barras
            # antes de salir; aquí empleamos hold_max como techo temporal y
            # detectamos el cruce sostenido con una ventana corta interna).
            if not np.isnan(target_level) and close_arr[t] > target_level:
                if target_hit_idx == -1:
                    target_hit_idx = t
            else:
                target_hit_idx = -1

            target_confirmed = (
                target_hit_idx != -1
                and (t - target_hit_idx) >= 0
                and close_arr[t] > target_level
            )

            # (c) tiempo máximo agotado
            time_exit = bars_held >= hold_max

            do_exit = trend_broken or target_confirmed or time_exit

            if do_exit:
                exits.iat[t] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                target_hit_idx = -1

    return entries, exits