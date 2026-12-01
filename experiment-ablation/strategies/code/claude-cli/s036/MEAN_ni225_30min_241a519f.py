import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Cierre de hueco bajista en la apertura de Tokio (Nikkei) - 30min
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    "atr_period": (5, 30, "int"),      # ventana ATR (normaliza el hueco y fija el stop)
    "gap_thresh": (0.2, 2.5, "float"), # umbral de hueco bajista, en múltiplos de ATR
    "vol_window": (10, 40, "int"),     # nº de sesiones para la mediana de volumen
    "stop_atr": (0.5, 4.0, "float"),   # distancia del stop, en múltiplos de ATR
}


def _session_helpers(df):
    """Marca la primera y la segunda barra de cada sesión (día natural UTC)."""
    day = pd.Series(df.index.date, index=df.index)
    is_first_bar = day.ne(day.shift(1))
    is_first_bar.iloc[0] = True
    is_second_bar = is_first_bar.shift(1, fill_value=False)
    return is_first_bar, is_second_bar


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, atr_period, gap_thresh, vol_window, stop_atr):
    close = df["close"]
    is_first_bar, is_second_bar = _session_helpers(df)

    atr = _atr(df, atr_period)
    atr_prev = atr.shift(1)  # ATR de la última barra completada (evita lookahead intrabarra)
    atr_safe = atr.replace(0.0, np.nan)

    # Hueco: cierre de la sesión previa (barra anterior) vs. cierre de la 1ª barra nueva
    prev_session_close = close.shift(1)
    gap = close - prev_session_close
    gap_norm = gap / atr_safe
    gap_norm_first = gap_norm.where(is_first_bar)

    # Referencia de "hueco cerrado": nivel de cierre previo, constante durante toda la sesión
    reference_close = prev_session_close.where(is_first_bar).ffill()

    # Volumen de la 1ª barra de cada sesión y su mediana de las `vol_window` sesiones previas
    first_bar_vol = df["volume"][is_first_bar]
    vol_median_hist = first_bar_vol.rolling(vol_window, min_periods=vol_window).median().shift(1)
    vol_median_hist_full = vol_median_hist.reindex(df.index).ffill()
    first_bar_vol_full = first_bar_vol.reindex(df.index).ffill()

    # Condiciones evaluadas en la 1ª barra, propagadas a la 2ª barra (donde se entra)
    cond_gap_first = is_first_bar & (gap_norm_first < -gap_thresh)
    cond_vol_first = is_first_bar & (first_bar_vol_full > vol_median_hist_full)

    entries_raw = (
        is_second_bar
        & cond_gap_first.shift(1, fill_value=False)
        & cond_vol_first.shift(1, fill_value=False)
    )

    entry_price = df["open"].where(entries_raw).ffill()
    entry_atr = atr_prev.where(entries_raw).ffill()
    stop_level = entry_price - stop_atr * entry_atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["gap"] = gap
    out["gap_norm"] = gap_norm
    out["reference_close"] = reference_close
    out["first_bar_volume"] = first_bar_vol_full
    out["vol_median_hist"] = vol_median_hist_full
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    return out


def generate_signals(df, atr_period, gap_thresh, vol_window, stop_atr):
    ind = indicators(df, atr_period, gap_thresh, vol_window, stop_atr)
    is_first_bar, is_second_bar = _session_helpers(df)

    cond_gap_first = is_first_bar & (ind["gap_norm"] < -gap_thresh)
    cond_vol_first = is_first_bar & (ind["first_bar_volume"] > ind["vol_median_hist"])

    entries = (
        is_second_bar
        & cond_gap_first.shift(1, fill_value=False)
        & cond_vol_first.shift(1, fill_value=False)
    ).fillna(False)

    # Salida 1: el precio recupera el cierre previo a la apertura (hueco cerrado)
    exit_gap_closed = df["close"] >= ind["reference_close"]

    # Salida 2: cierre de la sesión de contado japonesa del mismo día (barra 05:30 UTC en 30min)
    exit_time_cutoff = (df.index.hour == 5) & (df.index.minute == 30)
    exit_time_cutoff = pd.Series(exit_time_cutoff, index=df.index)

    # Salida 3: stop en stop_atr * ATR por debajo del precio de entrada
    exit_stop = df["low"] < ind["stop_level"]

    exits = (exit_gap_closed | exit_time_cutoff | exit_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits