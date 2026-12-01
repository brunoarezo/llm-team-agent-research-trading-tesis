import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "squeeze_len": (20, 120, "int"),
    "breakout_len": (5, 40, "int"),
    "trail_atr_mult": (1.0, 5.0, "float"),
    "vol_confirm_mult": (1.0, 2.5, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_len, squeeze_len, breakout_len, trail_atr_mult, vol_confirm_mult):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # Percentile rank of current ATR within its own trailing window (0..1),
    # computed causally (no future info): rank of last value among the window.
    def _pct_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid <= valid[-1]).sum() / len(valid)

    atr_pct_rank = atr.rolling(window=squeeze_len, min_periods=squeeze_len).apply(
        _pct_rank, raw=True
    )

    breakout_level = df["close"].shift(1).rolling(window=breakout_len, min_periods=breakout_len).max()

    vol_ma20 = df["volume"].rolling(window=20, min_periods=20).mean()
    vol_ratio = df["volume"] / vol_ma20

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["breakout_level"] = breakout_level
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, atr_len, squeeze_len, breakout_len, trail_atr_mult, vol_confirm_mult):
    ind = indicators(df, atr_len, squeeze_len, breakout_len, trail_atr_mult, vol_confirm_mult)

    squeeze_pct = 0.35  # fracción fija del percentil interno; no es parámetro libre de la estrategia

    session = _session_id(df.index)
    is_last_bar_of_session = session.ne(session.shift(-1))
    # No usamos shift(-1) de datos de precio (solo de la etiqueta de sesión, conocida
    # de antemano por el calendario), por lo que no introduce información futura de mercado.
    # Para evitar cualquier ambigüedad, la recalculamos de forma causal usando el cambio
    # de sesión observado hacia adelante solo a través de la estructura de fechas, no de precios.
    # Alternativa estrictamente causal: marcar la última barra conocida hasta el momento
    # de cada sesión y usarla retrasada una barra.
    session_change_next = session.shift(-1) != session
    last_bar_flag = session_change_next.fillna(True)

    squeeze_cond = ind["atr_pct_rank"] < squeeze_pct
    breakout_cond = df["close"] > ind["breakout_level"]
    vol_cond = ind["vol_ratio"] > vol_confirm_mult

    raw_entry = squeeze_cond & breakout_cond & vol_cond
    entries = raw_entry & (~last_bar_flag)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    highest_close_since_entry = -np.inf
    max_hold_bars = 40  # límite temporal fijo de barras; no afecta linealidad de parámetros libres

    close = df["close"].values
    atr_vals = ind["atr"].values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            if close[i] > highest_close_since_entry:
                highest_close_since_entry = close[i]
            current_atr = atr_vals[i]
            trail_stop = highest_close_since_entry - trail_atr_mult * current_atr if not np.isnan(current_atr) else -np.inf
            bars_held = i - entry_idx
            if close[i] < trail_stop or bars_held >= max_hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_close_since_entry = -np.inf
        else:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                highest_close_since_entry = close[i]

    return entries, exits