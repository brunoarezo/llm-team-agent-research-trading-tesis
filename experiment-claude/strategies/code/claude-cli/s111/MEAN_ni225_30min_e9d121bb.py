import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 6, "int"),
    "ext_atr": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 16, "int"),
}


def _session_id(idx):
    # Agrupa cada barra en su día de sesión (fecha calendario del índice).
    return idx.normalize()


def indicators(df, or_bars, ext_atr, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    session = _session_id(df.index)

    # ATR calculado sobre barras ya cerradas (shift(1) evita usar la barra actual)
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

    # Numero de orden de barra dentro de cada sesion (0-indexado)
    bar_in_session = df.groupby(session).cumcount()

    # Rango de apertura: max/min de las primeras or_bars barras (ya cerradas) de la sesion.
    # Se calcula usando solo barras con bar_in_session < or_bars, expandido y luego
    # "congelado" (ffill) desde la barra or_bars en adelante para no mirar al futuro.
    is_or_bar = bar_in_session < or_bars
    or_high_running = high.where(is_or_bar).groupby(session).cummax()
    or_low_running = low.where(is_or_bar).groupby(session).cummin()
    # El rango solo queda "cerrado y valido" a partir de la barra or_bars (0-indexado),
    # es decir cuando bar_in_session >= or_bars, usando el valor acumulado hasta la
    # ultima barra de apertura (que ya esta cerrada porque son barras previas).
    or_high_final = or_high_running.groupby(session).ffill()
    or_low_final = or_low_running.groupby(session).ffill()

    or_high = or_high_final.where(bar_in_session >= or_bars)
    or_low = or_low_final.where(bar_in_session >= or_bars)

    # ATR de referencia: el ultimo valor de ATR calculado antes del inicio de la sesion
    # (barra con bar_in_session == 0 usa el ATR de shift(1), que es de la sesion anterior).
    atr_at_session_start = atr.where(bar_in_session == 0).groupby(session).ffill()
    atr_at_session_start = atr_at_session_start.groupby(session).transform(
        lambda s: s.ffill()
    )
    # Aseguramos alineacion: el ATR de referencia es el que existia al cerrar la ultima
    # barra previa al inicio de sesion (bar_in_session==0 -> atr.shift(1) en ese punto).
    ref_atr = atr.where(bar_in_session == 0)
    ref_atr = ref_atr.groupby(session).ffill()

    extension = or_low - close  # positivo si close esta por debajo del minimo del rango
    ext_in_atr = extension / ref_atr.replace(0, np.nan)

    midpoint = (open_ + close) / 2.0  # punto medio propio de la barra (no futuro)
    rejection = close > midpoint

    bars_since_session_start = bar_in_session

    out = pd.DataFrame(
        {
            "or_high": or_high,
            "or_low": or_low,
            "ref_atr": ref_atr,
            "extension": extension,
            "ext_in_atr": ext_in_atr,
            "rejection": rejection.astype(float),
            "bar_in_session": bars_since_session_start.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_bars, ext_atr, atr_n, hold_bars):
    ind = indicators(df, or_bars, ext_atr, atr_n, hold_bars)
    close = df["close"]

    session = _session_id(df.index)
    bar_in_session = ind["bar_in_session"]
    or_low = ind["or_low"]
    ext_in_atr = ind["ext_in_atr"]
    rejection = ind["rejection"] > 0.5

    valid_or = bar_in_session >= or_bars
    has_extension = ext_in_atr >= ext_atr

    entries = valid_or & has_extension & rejection & close.notna() & or_low.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    session_values = session.values
    close_values = close.values
    or_low_values = or_low.values
    entries_values = entries.values

    entry_indices = np.where(entries_values)[0]

    for start_idx in entry_indices:
        current_session = session_values[start_idx]
        target = or_low_values[start_idx]
        exit_idx = None
        max_idx = min(start_idx + hold_bars, n - 1)
        for j in range(start_idx + 1, max_idx + 1):
            if session_values[j] != current_session:
                # Fin de la sesion japonesa: salir en la ultima barra de la sesion anterior
                exit_idx = j - 1 if j - 1 > start_idx else None
                break
            if not np.isnan(close_values[j]) and not np.isnan(target) and close_values[j] >= target:
                exit_idx = j
                break
        else:
            exit_idx = max_idx if max_idx > start_idx else None

        if exit_idx is not None and exit_idx < n and exit_idx > start_idx:
            exits.iloc[exit_idx] = True
        elif start_idx + 1 < n:
            # Salida forzada por tiempo si no se determino salida dentro del bucle
            exits.iloc[min(start_idx + hold_bars, n - 1)] = True

    entries = entries & ~exits

    return entries, exits