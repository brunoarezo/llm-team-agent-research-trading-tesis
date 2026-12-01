import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ratio_max": (0.3, 1.3, "float"),
    "hold_bars": (1, 24, "int"),
}

# Horas fijas de la sesión regular americana (hora del timestamp de inicio de
# barra, no son parámetros libres: son un hecho de calendario del mercado).
_RTH_OPEN_HOUR = 9   # barra 9:00-10:00, contiene la apertura 9:30
_RTH_LAST_HOUR = 15  # barra 15:00-16:00, última barra completa antes del cierre 16:00


def _daily_context(df):
    """Construye, de forma causal (sin usar información futura), el día
    calendario de cada barra, la hora, el marcador de primera barra del día
    y el rango verdadero 'en curso' (running true range) del día."""
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_first_bar_of_day = day.ne(day.shift(1))
    is_first_bar_of_day.iloc[0] = True

    # Máximo/mínimo acumulados dentro de cada día: en la barra t solo usan
    # datos de ese mismo día hasta t (causal).
    running_high = df["high"].groupby(day).cummax()
    running_low = df["low"].groupby(day).cummin()

    # Cierre del día anterior, capturado en la primera barra del día y
    # propagado hacia adelante (ffill solo usa información pasada).
    prev_close_at_open = df["close"].shift(1).where(is_first_bar_of_day)
    prev_day_close = prev_close_at_open.ffill()

    tr_components = pd.concat(
        [
            running_high - running_low,
            (running_high - prev_day_close).abs(),
            (running_low - prev_day_close).abs(),
        ],
        axis=1,
    )
    running_tr = tr_components.max(axis=1, skipna=True)

    return day, hour, running_tr


def _range_ratio(df, day, running_tr, atr_n):
    """Ratio entre el rango verdadero 'en curso' del día y la media del
    rango verdadero de los atr_n días previos (ya cerrados, sin incluir el
    día actual)."""
    daily_tr_last = running_tr.groupby(day).last()
    daily_baseline = daily_tr_last.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    baseline_by_bar = day.map(daily_baseline)
    ratio = running_tr / baseline_by_bar
    return ratio, baseline_by_bar


def indicators(df, atr_n, ratio_max, hold_bars):
    day, hour, running_tr = _daily_context(df)
    ratio, baseline_by_bar = _range_ratio(df, day, running_tr, atr_n)

    is_last_rth_bar = hour.eq(_RTH_LAST_HOUR)
    is_first_rth_bar = hour.eq(_RTH_OPEN_HOUR)

    out = pd.DataFrame(index=df.index)
    out["running_true_range"] = running_tr
    out["range_baseline"] = baseline_by_bar
    out["range_ratio"] = ratio
    out["is_last_rth_bar"] = is_last_rth_bar.astype(float)
    out["is_first_rth_bar"] = is_first_rth_bar.astype(float)
    return out


def generate_signals(df, atr_n, ratio_max, hold_bars):
    day, hour, running_tr = _daily_context(df)
    ratio, baseline_by_bar = _range_ratio(df, day, running_tr, atr_n)

    is_last_rth_bar = hour.eq(_RTH_LAST_HOUR)
    is_first_rth_bar = hour.eq(_RTH_OPEN_HOUR)

    contraction_ok = ratio.lt(ratio_max) & baseline_by_bar.notna() & running_tr.notna()

    entries = (is_last_rth_bar & contraction_ok).fillna(False).astype(bool)

    # Salida por tiempo máximo de tenencia (hold_bars barras desde la entrada).
    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())
    hold_exit = pd.Series(False, index=df.index)
    if entry_positions.size > 0:
        target_positions = entry_positions + int(hold_bars)
        valid = target_positions < n
        hold_exit.iloc[target_positions[valid]] = True

    # Salida por apertura de la sesión regular del día siguiente.
    exits = (is_first_rth_bar | hold_exit).fillna(False).astype(bool)

    return entries, exits