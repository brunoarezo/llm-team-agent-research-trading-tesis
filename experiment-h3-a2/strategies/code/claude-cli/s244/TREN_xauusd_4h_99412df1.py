import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (10, 40, "int"),
    "slow_n": (40, 150, "int"),
    "act_n": (3, 20, "int"),
    "act_pct": (20.0, 60.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast_n, slow_n, act_n, act_pct, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_fast = close.rolling(fast_n, min_periods=fast_n).mean()
    sma_slow = close.rolling(slow_n, min_periods=slow_n).mean()

    # Actividad de tics aproximada por volumen: media móvil corta de actividad
    vol_ma_act = volume.rolling(act_n, min_periods=act_n).mean()

    # Referencia de actividad "normal": percentil act_pct sobre las últimas
    # 200 barras (ventana fija, definida por la idea, no es un parámetro libre
    # porque no aporta grados de libertad adicionales al comportamiento).
    vol_lookback = 200
    q = act_pct / 100.0
    vol_pct = volume.rolling(
        vol_lookback, min_periods=max(vol_lookback // 4, act_n)
    ).quantile(q)

    uptrend = sma_fast > sma_slow
    pullback = close < sma_fast
    low_activity = vol_ma_act < vol_pct
    above_fast = close > sma_fast
    below_slow = close < sma_slow

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["vol_ma_act"] = vol_ma_act
    out["vol_pct_threshold"] = vol_pct
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    out["low_activity"] = low_activity.astype(float)
    out["above_fast"] = above_fast.astype(float)
    out["below_slow"] = below_slow.astype(float)
    return out


def generate_signals(df, fast_n, slow_n, act_n, act_pct, hold_max):
    ind = indicators(df, fast_n, slow_n, act_n, act_pct, hold_max)

    uptrend = ind["uptrend"] > 0.5
    pullback = ind["pullback"] > 0.5
    low_activity = ind["low_activity"] > 0.5

    entry_signal = (uptrend & pullback & low_activity).fillna(False)

    above_fast = ind["above_fast"] > 0.5
    # Dos barras consecutivas por encima de la media rápida: solo usa la
    # barra actual y la anterior, ambas ya cerradas.
    two_consec_above = (above_fast & above_fast.shift(1).fillna(False)).fillna(False)

    below_slow = (ind["below_slow"] > 0.5).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_vals = entry_signal.to_numpy()
    two_consec_vals = two_consec_above.to_numpy()
    below_slow_vals = below_slow.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            hit_hold_max = bars_held >= hold_max
            if two_consec_vals[i] or below_slow_vals[i] or hit_hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits