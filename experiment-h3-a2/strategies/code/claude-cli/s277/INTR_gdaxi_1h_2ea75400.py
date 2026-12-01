import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_min": (0.1, 1.2, "float"),
    "sma_n": (10, 100, "int"),
    "hold_bars": (1, 8, "int"),
}


def _first_bar_flags(df):
    # Primera barra de cada día de contado: su fecha difiere de la fila anterior.
    # Solo usa la etiqueta de fecha de la barra actual y de la anterior (shift(1),
    # nunca shift(-1)), es información puramente calendárica, no de precio.
    dates = pd.Series(df.index, index=df.index).apply(lambda t: t.date() if hasattr(t, "date") else t)
    prev_dates = dates.shift(1)
    is_first = dates.ne(prev_dates)
    is_first.iloc[0] = True
    return is_first


def indicators(df, atr_n, gap_min, sma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    is_first_bar = _first_bar_flags(df)
    # Hueco de apertura: solo tiene sentido económico en la primera barra del día,
    # pero se calcula para todas las filas usando exclusivamente el cierre anterior.
    gap = open_ - prev_close

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr"] = atr
    out["sma"] = sma
    out["is_first_bar"] = is_first_bar.astype(float)
    out["bar_body"] = close - open_
    return out


def generate_signals(df, atr_n, gap_min, sma_n, hold_bars):
    ind = indicators(df, atr_n, gap_min, sma_n, hold_bars)

    close = df["close"]
    open_ = df["open"]

    gap = ind["gap"]
    atr = ind["atr"]
    sma = ind["sma"]
    is_first_bar = ind["is_first_bar"].astype(bool)

    cond_gap_up = gap > 0
    cond_gap_size = gap.abs() > (gap_min * atr)
    cond_confirm = close > open_
    cond_trend = close > sma

    entries = (is_first_bar & cond_gap_up & cond_gap_size & cond_confirm & cond_trend).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, np.nan)
    entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    have_entry = ~entry_idx.isna()
    bars_since_entry = idx_arr - entry_idx.values

    entry_open = open_.where(entries).ffill()

    # Salida programada: exactamente hold_bars barras después de la entrada.
    hold_exit = have_entry & (bars_since_entry == hold_bars)

    # Invalidación: la barra cierra por debajo del open de la barra de entrada,
    # solo se evalúa mientras la posición sigue formalmente dentro de su ventana.
    invalidation = have_entry & (bars_since_entry >= 0) & (bars_since_entry <= hold_bars) & (close < entry_open)

    # Red de seguridad: nunca cruzar la noche. Si arranca un nuevo día de sesión
    # y la contabilidad todavía marca una posición abierta de un día anterior
    # (porque hold_bars es mayor que la sesión restante), se fuerza el cierre.
    new_day_safety = is_first_bar & (~entries) & have_entry & (bars_since_entry <= hold_bars)

    exits = (hold_exit | invalidation | new_day_safety).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits