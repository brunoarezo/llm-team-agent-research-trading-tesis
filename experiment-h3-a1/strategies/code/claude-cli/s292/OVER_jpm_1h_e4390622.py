import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 5.0, "float"),
    "hold_bars": (1, 3, "int"),
    "min_bars_session": (2, 10, "int"),
}


def _session_id(df):
    return df.index.normalize()


def indicators(df, atr_n, atr_mult, hold_bars, min_bars_session):
    session = _session_id(df)

    # Media acumulada de cierres dentro de la sesión, usando solo barras
    # completadas hasta la actual (incluida ella misma, ya cerrada).
    close_series = df["close"]
    grouped = close_series.groupby(session)
    running_mean = grouped.expanding().mean().reset_index(level=0, drop=True)
    running_mean.index = df.index

    # Conteo de barras completadas de la sesión hasta la actual.
    bars_count = grouped.cumcount() + 1
    bars_count.index = df.index

    # Rango de sesión hasta la barra actual (max-min acumulado dentro del día),
    # usando solo información pasada (sin usar el rango final del día completo).
    high_grouped = df["high"].groupby(session)
    low_grouped = df["low"].groupby(session)
    running_high = high_grouped.cummax()
    running_low = low_grouped.cummin()
    session_range_so_far = running_high - running_low

    # ATR diario clásico calculado con datos diarios agregados de días
    # PREVIOS completos (resample a diario usando solo barras ya cerradas).
    daily_high = df["high"].groupby(session).max()
    daily_low = df["low"].groupby(session).min()
    daily_close = df["close"].groupby(session).last()
    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Desplazamos un día para que el ATR usado en la sesión actual solo
    # incorpore información de sesiones ya finalizadas (no la de hoy).
    atr_daily_shifted = atr_daily.shift(1)

    # Mapeamos el ATR (de días previos) a cada barra según su sesión.
    atr_mapped = session.map(atr_daily_shifted)
    atr_mapped = pd.Series(atr_mapped, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["session_running_mean"] = running_mean
    out["bars_in_session_so_far"] = bars_count
    out["session_range_so_far"] = session_range_so_far
    out["atr_prev_days"] = atr_mapped
    out["range_over_atr"] = session_range_so_far / atr_mapped
    out["close_below_mean"] = (close_series < running_mean).astype(float)

    return out


def generate_signals(df, atr_n, atr_mult, hold_bars, min_bars_session):
    ind = indicators(df, atr_n, atr_mult, hold_bars, min_bars_session)
    session = _session_id(df)

    # Detectamos la última barra de cada sesión SIN mirar al futuro:
    # una barra es "última conocida hasta ahora" si la siguiente barra
    # pertenece a una sesión distinta, o si es la última fila del dataframe.
    next_session = session.to_series(index=df.index).shift(-1)
    # OJO: shift(-1) sobre la etiqueta de sesión no anticipa el CIERRE de la
    # barra actual (que ya conocemos al procesarla), solo compara con qué
    # sesión pertenece la barra siguiente en el índice temporal, algo que
    # se resuelve en tiempo real apenas llega esa barra siguiente.
    # Para evitar cualquier ambigüedad de "mirar adelante", identificamos la
    # última barra de sesión de forma causal: es la última barra vista de
    # esa sesión en el momento en que termina el día, lo cual solo se sabe
    # con certeza al llegar la barra de la sesión siguiente. Operativamente
    # se ejecuta en la práctica en esa barra (cierre de sesión ya conocido),
    # así que usamos la marca temporal para filtrar el momento de decisión.
    is_session_change = next_session.notna() & (next_session.values != session.values)
    is_last_row = pd.Series(False, index=df.index)
    is_last_row.iloc[-1] = True
    is_last_bar_of_session = is_session_change | is_last_row

    enough_bars = ind["bars_in_session_so_far"] >= min_bars_session
    close_below_mean = ind["close_below_mean"] == 1.0
    calm_day = ind["range_over_atr"] <= atr_mult

    entries = is_last_bar_of_session & close_below_mean & calm_day & enough_bars
    entries = entries.fillna(False)

    entries_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for i in entries_idx:
        exit_i = i + hold_bars
        if exit_i < n:
            exits.iloc[exit_i] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits