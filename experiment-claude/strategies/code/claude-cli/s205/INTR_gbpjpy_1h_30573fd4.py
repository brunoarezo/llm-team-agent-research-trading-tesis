import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_londres": (6, 10, "int"),
    "n_asia": (4, 12, "int"),
    "n_atr": (8, 30, "int"),
    "k_umbral": (0.3, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _atr_pct(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr / close


def _session_return(df, hora_londres, n_asia):
    """Retorno acumulado de la sesión asiática ya cerrada.

    Para cada barra i cuya hora == hora_londres, se toma el close de la
    última barra anterior a i con hora < hora_londres (la barra i-1, dado
    que las barras son horarias consecutivas) y se compara contra el close
    de n_asia barras antes de esa barra de referencia. Solo usa información
    estrictamente anterior a la barra actual.
    """
    idx = df.index
    hours = idx.hour if hasattr(idx, "hour") else pd.Index(idx).hour

    close = df["close"]
    n = len(df)
    r = pd.Series(np.nan, index=idx)

    is_london_open = hours == hora_londres

    ref_close = close.shift(1)  # última barra cerrada antes de la actual
    base_close = close.shift(1 + n_asia)  # n_asia barras antes de esa referencia

    ratio = ref_close / base_close - 1.0
    r = ratio.where(is_london_open)
    return r, is_london_open


def indicators(df, hora_londres, n_asia, n_atr, k_umbral, hold_bars):
    atr_pct = _atr_pct(df, n_atr)
    session_ret, is_london_open = _session_return(df, hora_londres, n_asia)

    umbral_dinamico = k_umbral * atr_pct

    out = pd.DataFrame(index=df.index)
    out["atr_pct"] = atr_pct
    out["session_return"] = session_ret
    out["umbral_dinamico"] = umbral_dinamico
    out["is_london_open"] = is_london_open.astype(float)
    out["condicion"] = (session_ret >= umbral_dinamico).astype(float)
    return out


def generate_signals(df, hora_londres, n_asia, n_atr, k_umbral, hold_bars):
    ind = indicators(df, hora_londres, n_asia, n_atr, k_umbral, hold_bars)

    idx = df.index
    n = len(df)

    valid = (
        ind["session_return"].notna()
        & ind["atr_pct"].notna()
        & (ind["is_london_open"] > 0)
    )
    raw_entry = valid & (ind["session_return"] >= ind["umbral_dinamico"])

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    dates = idx.normalize() if hasattr(idx, "normalize") else pd.to_datetime(idx).normalize()

    entry_active = False
    entry_pos = -1
    entry_low = np.nan
    last_entry_day = None

    close = df["close"].values
    low = df["low"].values
    raw_entry_vals = raw_entry.values
    dates_vals = np.asarray(dates)

    for i in range(n):
        # Gestionar salida de posición abierta antes de evaluar nueva entrada
        if entry_active:
            bars_since = i - entry_pos
            close_below_entry_low = close[i] < entry_low
            reached_hold = bars_since >= hold_bars
            if close_below_entry_low or reached_hold:
                exits.iloc[i] = True
                entry_active = False
                entry_pos = -1
                entry_low = np.nan

        # Evaluar nueva entrada solo si no hay posición activa y no hubo
        # entrada ya ese mismo día hábil (sin reentrada el mismo día)
        if not entry_active and raw_entry_vals[i]:
            current_day = dates_vals[i]
            if last_entry_day is None or current_day != last_entry_day:
                entries.iloc[i] = True
                entry_active = True
                entry_pos = i
                entry_low = low[i]
                last_entry_day = current_day

    return entries, exits