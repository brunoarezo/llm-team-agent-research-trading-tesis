import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "weekend_drop": (0.3, 2.5, "float"),
    "hold_bars": (3, 30, "int"),
    "target_pct": (0.005, 0.05, "float"),
}


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    return atr


def indicators(df, atr_period, weekend_drop, hold_bars, target_pct):
    close = df["close"]
    atr = _atr(df, atr_period)

    dow = df.index.dayofweek  # 0 = Monday
    is_monday = pd.Series(dow == 0, index=df.index)

    # Último cierre del viernes conocido: se propaga hacia adelante (ffill),
    # usando solo información ya observada (sin mirar al futuro).
    friday_close_raw = close.where(pd.Series(dow == 4, index=df.index))
    last_friday_close = friday_close_raw.ffill()

    # Retorno acumulado desde el último cierre del viernes hasta la barra actual.
    weekend_return = (close - last_friday_close) / last_friday_close

    # Normalizado por ATR en términos de precio (ATR / close da una escala comparable).
    atr_frac = atr / close
    weekend_return_atr = weekend_return / atr_frac.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["last_friday_close"] = last_friday_close
    out["weekend_return"] = weekend_return
    out["weekend_return_atr"] = weekend_return_atr
    out["is_monday"] = is_monday.astype(float)
    return out


def generate_signals(df, atr_period, weekend_drop, hold_bars, target_pct):
    close = df["close"]
    ind = indicators(df, atr_period, weekend_drop, hold_bars, target_pct)

    weekend_return_atr = ind["weekend_return_atr"]
    is_monday = ind["is_monday"] == 1.0

    dow = df.index.dayofweek
    monday_series = pd.Series(dow == 0, index=df.index)
    prev_was_monday = monday_series.shift(1).fillna(False)
    # Primera barra cerrada del lunes: es lunes y la barra anterior no lo era.
    is_first_monday_bar = is_monday & (~prev_was_monday)

    condition = weekend_return_atr <= -weekend_drop
    entries = (is_first_monday_bar & condition).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values

    for i in entry_idx:
        entry_price = close_vals[i]
        target_price = entry_price * (1.0 + target_pct)
        end_bar = min(i + hold_bars, n - 1)
        exit_pos = end_bar
        for j in range(i + 1, end_bar + 1):
            if close_vals[j] >= target_price:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits