import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 300, "int"),
    "dr_n": (3, 20, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.8, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, dr_n, atr_n, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    close_lag = close.shift(dr_n)
    ret_dr = close / close_lag - 1.0

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    shock_threshold = -k_atr * atr_pct

    regime_alive = close > sma
    shock = ret_dr < shock_threshold
    stall = close > low.shift(1)

    # techo de reconstitución: máximo de close de las dr_n barras previas a la
    # sacudida actual, es decir el máximo de close[dr_n] .. close[1]
    pre_shock_high = close.shift(1).rolling(dr_n, min_periods=dr_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_dr"] = ret_dr
    out["atr_pct"] = atr_pct
    out["shock_threshold"] = shock_threshold
    out["regime_alive"] = regime_alive.astype(float)
    out["shock"] = shock.astype(float)
    out["stall"] = stall.astype(float)
    out["pre_shock_high"] = pre_shock_high
    return out


def generate_signals(df, ma_n, dr_n, atr_n, k_atr, hold_max):
    ind = indicators(df, ma_n, dr_n, atr_n, k_atr, hold_max)
    close = df["close"]

    regime_alive = ind["regime_alive"] > 0.5
    shock = ind["shock"] > 0.5
    stall = ind["stall"] > 0.5

    condition = regime_alive & shock & stall

    prev_condition = condition.shift(1).fillna(False)
    # se re-arma cuando la sacudida se pierde: dispara solo cuando pasamos de
    # "no sacudida" a "sacudida" (o de no-condicion a condicion)
    prev_shock = shock.shift(1).fillna(False)
    entries = condition & (~prev_shock)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma"].to_numpy()
    pre_shock_high_arr = ind["pre_shock_high"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target = np.nan
    sma_at_hold = np.nan

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                target = pre_shock_high_arr[i]
        else:
            bars_held = i - entry_idx
            cond_reconstituted = (
                not np.isnan(target) and close_arr[i] >= target
            )
            cond_regime_dead = (
                not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]
            )
            cond_hold = bars_held >= hold_max

            if cond_reconstituted or cond_regime_dead or cond_hold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target = np.nan

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits