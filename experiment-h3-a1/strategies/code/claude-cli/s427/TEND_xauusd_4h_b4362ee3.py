import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (15, 150, "int"),
    "mom_thresh": (0.1, 1.5, "float"),
    "trail_atr": (1.0, 6.0, "float"),
}


def indicators(df, mom_len, mom_thresh, trail_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retornos de 4h
    ret = close.pct_change()

    # Desviación típica de los retornos sobre la ventana mom_len
    vol = ret.rolling(window=mom_len, min_periods=mom_len).std()

    # Momento normalizado: desplazamiento acumulado / (vol * sqrt(mom_len))
    raw_disp = close / close.shift(mom_len) - 1.0
    denom = vol * math.sqrt(mom_len)
    denom = denom.replace(0.0, np.nan)
    mom_norm = raw_disp / denom

    # ATR(14) clásico (Wilder simplificado con media simple)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["mom_norm"] = mom_norm
    out["atr"] = atr
    out["vol"] = vol
    return out


def generate_signals(df, mom_len, mom_thresh, trail_atr):
    ind = indicators(df, mom_len, mom_thresh, trail_atr)
    close = df["close"]
    mom_norm = ind["mom_norm"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = -np.inf

    mom_vals = mom_norm.values
    atr_vals = atr.values
    close_vals = close.values

    for i in range(n):
        m = mom_vals[i]
        a = atr_vals[i]
        c = close_vals[i]

        if in_position:
            if c > running_max_close:
                running_max_close = c

            trail_stop = running_max_close - trail_atr * a if not np.isnan(a) else np.nan
            momentum_lost = (not np.isnan(m)) and (m < 0.0)
            vol_stop_hit = (not np.isnan(trail_stop)) and (c <= trail_stop)

            if momentum_lost or vol_stop_hit:
                exits.iloc[i] = True
                in_position = False
                running_max_close = -np.inf
        else:
            if (not np.isnan(m)) and m >= mom_thresh:
                entries.iloc[i] = True
                in_position = True
                running_max_close = c

    return entries, exits