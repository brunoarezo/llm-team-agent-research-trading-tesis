import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (4, 20, "int"),
    "caida_min": (0.8, 4.0, "float"),
    "act_frac": (0.3, 0.9, "float"),
    "absorcion": (0.2, 0.8, "float"),
    "regimen_n": (150, 700, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, ret_n, caida_min, act_frac, absorcion, regimen_n):
    atr = _atr(df, ret_n)

    ret_acum = df["close"] - df["close"].shift(ret_n)
    caida_norm = ret_acum / atr

    vol_max_prev = df["volume"].rolling(ret_n, min_periods=ret_n).max()
    act_ratio = df["volume"] / vol_max_prev

    rango_barra = (df["high"] - df["low"]).replace(0, np.nan)
    absorcion_ratio = (df["close"] - df["low"]) / rango_barra

    sma_regimen = df["close"].rolling(regimen_n, min_periods=regimen_n).mean()

    max_prev_ret_n = df["high"].rolling(ret_n, min_periods=ret_n).max().shift(1)

    out = pd.DataFrame({
        "atr": atr,
        "caida_norm": caida_norm,
        "act_ratio": act_ratio,
        "absorcion_ratio": absorcion_ratio,
        "sma_regimen": sma_regimen,
        "max_prev_ret_n": max_prev_ret_n,
    }, index=df.index)
    return out


def generate_signals(df, ret_n, caida_min, act_frac, absorcion, regimen_n):
    ind = indicators(df, ret_n, caida_min, act_frac, absorcion, regimen_n)

    cond_caida = ind["caida_norm"] < -caida_min
    cond_actividad = df["volume"] < (ind["act_ratio"].mul(0) + df["volume"].rolling(ret_n, min_periods=ret_n).max()) * act_frac
    # recompute activity condition directly for clarity/correctness
    vol_max_prev = df["volume"].rolling(ret_n, min_periods=ret_n).max()
    cond_actividad = df["volume"] < vol_max_prev * act_frac

    cond_absorcion = ind["absorcion_ratio"] > absorcion
    cond_regimen = df["close"] > ind["sma_regimen"]

    entries = cond_caida & cond_actividad & cond_absorcion & cond_regimen
    entries = entries.fillna(False)

    stop_atr = 1.5
    hold_max = 48

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    high = df["high"].values
    atr_vals = ind["atr"].values
    target_vals = ind["max_prev_ret_n"].values
    entries_vals = entries.values

    in_pos = False
    bars_in_pos = 0
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            hit_target = close[i] >= target_level
            hit_stop = close[i] < stop_level
            hit_time = bars_in_pos >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_vals[i]:
            if not np.isnan(atr_vals[i]) and not np.isnan(target_vals[i]):
                in_pos = True
                bars_in_pos = 0
                stop_level = low[i] - stop_atr * atr_vals[i]
                target_level = target_vals[i]
            else:
                entries.iloc[i] = False

    return entries, exits