import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.0003, 0.010, "float"),   # magnitud minima del hueco (en % del cierre del viernes) para considerarlo operable
    "gap_max": (1.0, 8.0, "float"),        # multiplo maximo de ATR% por encima del cual el hueco se considera dislocacion genuina (no se opera)
    "atr_n": (5, 50, "int"),               # numero de barras para el ATR% de referencia de volatilidad
    "hold_max": (6, 168, "int"),           # barras maximas (1h) que se mantiene la posicion antes de forzar la salida
}


def _weekly_reopen_gap(df, atr_n):
    """Calcula, solo con datos pasados/actuales, el flag de reapertura semanal,
    el hueco porcentual respecto al cierre del viernes previo y el ATR% de referencia."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / prev_close

    dow = pd.Series(df.index.dayofweek, index=df.index)
    prev_dow = dow.shift(1)
    # primera barra de la semana tras el cierre del viernes (dayofweek==4):
    # reapertura en domingo (6) o directamente en lunes (0) segun el feed del broker
    is_reopen = (prev_dow == 4) & (dow.isin([0, 6]))

    gap_pct = pd.Series(np.nan, index=df.index)
    valid = is_reopen & prev_close.notna()
    gap_pct[valid] = open_[valid] / prev_close[valid] - 1.0

    return prev_close, atr_pct, is_reopen, gap_pct


def indicators(df, gap_min, gap_max, atr_n, hold_max):
    prev_close, atr_pct, is_reopen, gap_pct = _weekly_reopen_gap(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["prev_friday_close"] = prev_close
    out["atr_pct"] = atr_pct
    out["is_weekly_reopen"] = is_reopen.astype(float)
    out["gap_pct"] = gap_pct
    out["gap_upper_bound"] = gap_max * atr_pct
    out["gap_lower_bound"] = -gap_min
    return out


def generate_signals(df, gap_min, gap_max, atr_n, hold_max):
    prev_close, atr_pct, is_reopen, gap_pct = _weekly_reopen_gap(df, atr_n)

    n = len(df)
    is_reopen_v = is_reopen.to_numpy()
    gap_v = gap_pct.to_numpy()
    atr_v = atr_pct.to_numpy()
    prev_close_v = prev_close.to_numpy()
    close_v = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_v[i] >= target or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
            continue

        if not is_reopen_v[i]:
            continue
        g = gap_v[i]
        a = atr_v[i]
        if np.isnan(g) or np.isnan(a):
            continue

        # solo hueco bajista (largo) y no mayor que gap_max veces el ATR%
        # (evita operar dislocaciones genuinas de fin de semana)
        if g < -gap_min and abs(g) <= gap_max * a:
            entries[i] = True
            in_position = True
            target = prev_close_v[i]
            bars_held = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)