import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (30, 120, "int"),
    "n_fast": (5, 30, "int"),
    "pullback_atr": (0.3, 2.0, "float"),
    "stop_atr": (1.5, 5.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()


def indicators(df, n_slow, n_fast, pullback_atr, stop_atr, atr_period):
    close = df["close"]

    sma_slow = close.rolling(n_slow, min_periods=n_slow).mean()
    slope_lag = max(int(n_slow / 2), 1)
    sma_slow_lag = sma_slow.shift(slope_lag)
    slope_up = sma_slow > sma_slow_lag

    regime_bull = (close > sma_slow) & slope_up

    atr = _atr(df, atr_period)

    # Máximo acumulado del régimen alcista (se reinicia cuando el régimen no es alcista)
    regime_id = (~regime_bull).cumsum()
    running_max_in_regime = close.where(regime_bull).groupby(regime_id).cummax()
    running_max_in_regime = running_max_in_regime.where(regime_bull)

    # Retroceso actual, en unidades de ATR, respecto al máximo acumulado del régimen
    pullback_depth_atr = (running_max_in_regime - close) / atr

    # ¿Hubo, en algún punto de las últimas n_fast barras (excluyendo la actual),
    # un retroceso >= pullback_atr desde el máximo del régimen?
    had_pullback_recent = (
        pullback_depth_atr.shift(1).rolling(n_fast, min_periods=n_fast).max() >= pullback_atr
    )

    highest_fast = close.shift(1).rolling(n_fast, min_periods=n_fast).max()
    lowest_fast = close.shift(1).rolling(n_fast, min_periods=n_fast).min()

    breakout = close > highest_fast
    breakdown = close < lowest_fast

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_slow_lag"] = sma_slow_lag
    out["slope_up"] = slope_up.astype(float)
    out["regime_bull"] = regime_bull.astype(float)
    out["atr"] = atr
    out["running_max_in_regime"] = running_max_in_regime
    out["pullback_depth_atr"] = pullback_depth_atr
    out["had_pullback_recent"] = had_pullback_recent.astype(float)
    out["highest_fast"] = highest_fast
    out["lowest_fast"] = lowest_fast
    out["breakout"] = breakout.astype(float)
    out["breakdown"] = breakdown.astype(float)
    return out


def generate_signals(df, n_slow, n_fast, pullback_atr, stop_atr, atr_period):
    ind = indicators(df, n_slow, n_fast, pullback_atr, stop_atr, atr_period)
    close = df["close"]

    regime_bull = ind["regime_bull"] > 0
    breakout = ind["breakout"] > 0
    breakdown = ind["breakdown"] > 0
    had_pullback_recent = ind["had_pullback_recent"] > 0
    sma_slow = ind["sma_slow"]
    atr = ind["atr"]

    entry_signal = regime_bull & breakout & had_pullback_recent
    entry_signal = entry_signal.fillna(False)

    exit_break = breakdown.fillna(False)
    exit_below_sma = (close < sma_slow).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    peak_since_entry = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entry_sig_vals = entry_signal.values
    exit_break_vals = exit_break.values
    exit_sma_vals = exit_below_sma.values

    for i in range(n):
        if in_position:
            c = close_vals[i]
            if not np.isnan(c):
                if np.isnan(peak_since_entry) or c > peak_since_entry:
                    peak_since_entry = c

            trailing_stop_hit = False
            a = atr_vals[i]
            if not np.isnan(peak_since_entry) and not np.isnan(a):
                trailing_stop_hit = c < (peak_since_entry - stop_atr * a)

            if exit_break_vals[i] or exit_sma_vals[i] or trailing_stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                peak_since_entry = np.nan
        else:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                peak_since_entry = close_vals[i]

    return entries, exits