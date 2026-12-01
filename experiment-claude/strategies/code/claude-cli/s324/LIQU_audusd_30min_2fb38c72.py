import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 200, "int"),
    "pct_tics": (5.0, 40.0, "float"),
    "atr_n": (5, 30, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, lookback, pct_tics, atr_n, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    lookback_i = int(lookback)
    atr_n_i = int(atr_n)

    # Percentil rolling del volumen de tics: rango de la barra actual dentro
    # de la ventana de las ultimas 'lookback' barras (incluyendola), en %.
    def rolling_pct_rank(s, window):
        out = np.full(len(s), np.nan)
        vals = s.values
        for i in range(len(vals)):
            start = max(0, i - window + 1)
            win = vals[start : i + 1]
            if len(win) == 0 or np.isnan(vals[i]):
                continue
            out[i] = (np.sum(win <= vals[i]) / len(win)) * 100.0
        return pd.Series(out, index=s.index)

    tick_pct_rank = rolling_pct_rank(volume, lookback_i)

    # ATR clasico sobre atr_n barras (usa solo datos pasados hasta la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n_i, min_periods=atr_n_i).mean()

    # Retorno de la barra y su magnitud relativa al ATR
    bar_return = close - open_
    bar_return_atr = bar_return / atr

    # Posicion del close dentro del rango de la propia barra (0=low,1=high)
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["tick_pct_rank"] = tick_pct_rank
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["bar_return_atr"] = bar_return_atr
    out["close_pos_in_range"] = close_pos_in_range
    return out


def generate_signals(df, lookback, pct_tics, atr_n, k_atr, hold_max):
    ind = indicators(df, lookback, pct_tics, atr_n, k_atr, hold_max)

    low_tick_activity = ind["tick_pct_rank"] <= pct_tics
    negative_bar = ind["bar_return"] < 0
    strong_drop = ind["bar_return_atr"].abs() >= k_atr
    lower_third_close = ind["close_pos_in_range"] <= (1.0 / 3.0)

    entry_condition = (
        low_tick_activity & negative_bar & strong_drop & lower_third_close
    )
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].values
    close = df["close"].values
    entry_cond_arr = entry_condition.values
    hold_max_i = int(hold_max)

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_high = high[i]
        else:
            bars_held = i - entry_idx
            hit_target = close[i] > entry_high
            timed_out = bars_held >= hold_max_i
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan

    return entries, exits