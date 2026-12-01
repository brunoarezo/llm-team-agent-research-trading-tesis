import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.003, 0.02, "float"),   # descuento mínimo de apertura exigido (0.3%-2%)
    "gap_max": (0.025, 0.09, "float"),   # descuento máximo admitido antes de descartar por "evento" (2.5%-9%)
    "hold_bars": (1, 8, "int"),          # barras máximas de permanencia tras la entrada
}


def _session_date(df):
    # Fecha de sesión por timestamp de cada barra (solo usa la propia barra).
    return pd.Series(df.index.date, index=df.index)


def indicators(df, gap_min, gap_max, hold_bars):
    date = _session_date(df)
    # Primera barra de la sesión: compara con la fecha de la barra ANTERIOR (pasado), nunca futuro.
    is_first_bar = (date != date.shift(1)).fillna(True)

    # Cierre de la barra anterior. Para la primera barra de la sesión, esto es
    # exactamente el cierre de la última barra de la sesión anterior (prev_close).
    prev_close = df["close"].shift(1)

    # Apertura de la barra actual (o1 cuando is_first_bar es True).
    o1 = df["open"]

    gap = o1 / prev_close - 1.0

    # Propaga el prev_close de sesión (fijado en la primera barra) hacia
    # adelante dentro de la misma sesión usando solo información ya conocida
    # en ese momento (ffill solo copia hacia adelante valores pasados).
    session_prev_close = prev_close.where(is_first_bar).ffill()

    first_bar_recovered = ((df["close"] > df["open"]) & is_first_bar).astype(float)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_close"] = prev_close
    out["session_prev_close"] = session_prev_close
    out["first_bar_recovered"] = first_bar_recovered
    return out


def generate_signals(df, gap_min, gap_max, hold_bars):
    ind = indicators(df, gap_min, gap_max, hold_bars)

    gap = ind["gap"]
    is_first_bar = ind["is_first_bar"].astype(bool)
    session_prev_close = ind["session_prev_close"]

    gap_down = (gap < -gap_min) & (gap > -gap_max)
    recovered_first_bar = df["close"] > df["open"]

    entries = (is_first_bar & gap_down & recovered_first_bar).fillna(False)

    n = len(df)
    idx = np.arange(n)

    # Barras transcurridas desde la última entrada (solo usa entradas pasadas/actuales,
    # propagadas con ffill: nunca mira hacia adelante).
    entry_positions = np.where(entries.values, idx, np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    has_entry = last_entry_idx.notna()
    bars_since_entry = pd.Series(idx, index=df.index) - last_entry_idx
    bars_since_entry = bars_since_entry.where(has_entry, np.nan)

    exit_hold = (bars_since_entry >= hold_bars).fillna(False)

    # El hueco ya se cerró: la prima quedó cobrada.
    exit_gap_closed = (df["close"] >= session_prev_close).fillna(False)

    # Cierre forzoso antes de asumir riesgo overnight: en vez de detectar la
    # "última barra de la sesión" (lo que exigiría mirar la barra siguiente,
    # es decir futuro), forzamos el cierre en cuanto comienza la sesión
    # siguiente (is_first_bar), que se determina solo con la fecha de la
    # barra actual y la anterior, sin ninguna barra futura.
    exit_new_session = is_first_bar

    exits = (exit_hold | exit_gap_closed | exit_new_session).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits