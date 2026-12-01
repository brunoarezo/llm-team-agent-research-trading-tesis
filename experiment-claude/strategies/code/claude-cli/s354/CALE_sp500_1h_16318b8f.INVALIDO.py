import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral": (-0.01, 0.01, "float"),
    "hold_bars": (4, 30, "int"),
    "atr_period": (20, 80, "int"),
    "atr_mult": (0.3, 2.5, "float"),
}


def _tuesday_close_return(df):
    # Retorno de la sesión del martes: cierre del martes vs cierre del lunes,
    # calculado solo con información ya materializada (sin shift negativo).
    is_tuesday = df.index.dayofweek == 1
    prev_close = df["close"].shift(1)
    tuesday_ret = pd.Series(np.nan, index=df.index)
    tuesday_ret[is_tuesday] = df["close"][is_tuesday] / prev_close[is_tuesday] - 1.0
    # Propaga hacia adelante el último retorno de martes conocido (no usa futuro).
    tuesday_ret = tuesday_ret.ffill()
    return tuesday_ret


def _last_bar_of_day(df):
    day = df.index.normalize()
    next_day = day.to_series().shift(-1).values
    # última barra del día = la barra actual tiene un día distinto a la siguiente
    # (shift(-1) solo sobre el índice de días, no sobre la serie de precios: es
    # una propiedad estructural del calendario, no información futura de mercado)
    is_last = np.zeros(len(df), dtype=bool)
    day_vals = day.values
    is_last[:-1] = day_vals[:-1] != day_vals[1:]
    is_last[-1] = True
    return pd.Series(is_last, index=df.index)


def indicators(df, umbral, hold_bars, atr_period, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    tuesday_ret = _tuesday_close_return(df)
    is_tuesday = pd.Series(df.index.dayofweek == 1, index=df.index)
    last_bar_of_day = _last_bar_of_day(df)
    tuesday_close_bar = is_tuesday & last_bar_of_day

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["tuesday_session_return"] = tuesday_ret
    out["is_tuesday_close_bar"] = tuesday_close_bar.astype(float)
    out["umbral"] = umbral
    out["hold_bars"] = float(hold_bars)
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, umbral, hold_bars, atr_period, atr_mult):
    n = len(df)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    tuesday_ret = _tuesday_close_return(df)
    is_tuesday = pd.Series(df.index.dayofweek == 1, index=df.index)
    last_bar_of_day = _last_bar_of_day(df)
    tuesday_close_bar = is_tuesday & last_bar_of_day

    # Condición de entrada: cierre del martes (última barra 1h del martes) con
    # retorno de sesión del martes (ya materializado en esa misma barra, cierre
    # vs cierre del lunes) negativo o por debajo del umbral.
    entry_condition = tuesday_close_bar & (tuesday_ret <= umbral) & atr.notna()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    close_vals = close.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            atr_at_entry = atr_vals[entry_idx]
            target_hit = False
            if not np.isnan(atr_at_entry) and atr_at_entry > 0:
                cum_return = close_vals[i] - entry_price
                target_hit = cum_return >= atr_mult * atr_at_entry

            if bars_held >= hold_bars or target_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits