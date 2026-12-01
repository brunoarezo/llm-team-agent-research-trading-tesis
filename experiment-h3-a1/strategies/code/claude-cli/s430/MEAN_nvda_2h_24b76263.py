import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pos_max": (0.1, 0.5, "float"),
    "drop_atr": (0.3, 2.0, "float"),
    "atr_len": (10, 40, "int"),
    "hold_bars": (1, 4, "int"),
}


def _session_bar_index(df):
    # Posición de cada barra dentro de su sesión (0 = primera barra del día).
    day = df.index.normalize()
    day_change = day.to_series(index=df.index).ne(day.to_series(index=df.index).shift(1))
    session_id = day_change.cumsum()
    bar_idx = session_id.groupby(session_id).cumcount()
    return bar_idx, session_id


def indicators(df, close_pos_max, drop_atr, atr_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    # ATR calculado solo con información hasta la barra anterior (se usa shift(1) al consumirlo).
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_prev = atr.shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng
    drop_size = open_ - close

    bar_idx, session_id = _session_bar_index(df)
    is_first_bar = (bar_idx == 0)

    out = pd.DataFrame(index=df.index)
    out["atr_prev"] = atr_prev
    out["close_pos"] = close_pos
    out["drop_size"] = drop_size
    out["drop_threshold"] = drop_atr * atr_prev
    out["bar_idx"] = bar_idx
    out["session_id"] = session_id
    out["is_first_bar"] = is_first_bar
    return out


def generate_signals(df, close_pos_max, drop_atr, atr_len, hold_bars):
    ind = indicators(df, close_pos_max, drop_atr, atr_len, hold_bars)

    close_pos = ind["close_pos"]
    drop_size = ind["drop_size"]
    drop_threshold = ind["drop_threshold"]
    is_first_bar = ind["is_first_bar"]
    bar_idx = ind["bar_idx"]
    session_id = ind["session_id"]

    # Señal detectada EN la primera barra de la sesión (usando solo datos de esa barra,
    # ya cerrada en el momento en que se evalúa).
    setup_on_first_bar = (
        is_first_bar
        & (close_pos < close_pos_max)
        & (drop_size > drop_threshold)
    )

    # La entrada se ejecuta en la barra SIGUIENTE a la que generó la señal (abrir en la
    # apertura de la barra siguiente), nunca usando datos de la barra en curso.
    entries = setup_on_first_bar.shift(1, fill_value=False)

    # Determinamos, para cada barra, cuál es la última barra de su sesión usando solo
    # información pasada/presente: una barra es "última del día" si la barra siguiente
    # pertenece a otra sesión o no existe. Esto se calcula comparando session_id actual
    # con el session_id de la barra siguiente, lo cual en el momento de decidir la salida
    # de la barra actual (al cierre de la barra actual) ya es información disponible,
    # porque simplemente es "¿la sesión cambia en la próxima barra?" conocido retro-
    # spectivamente al llegar a esa barra siguiente. Para evitar cualquier mirada al
    # futuro, en vez de eso marcamos el cierre de sesión usando el cambio de session_id
    # entre la barra actual y la ANTERIOR, es decir detectamos el inicio de la siguiente
    # sesión y cerramos la posición en la barra previa a ese inicio una vez que dicha
    # barra ya cerró (se evalúa al procesar la barra siguiente, con shift(1)).
    next_session_starts = (session_id != session_id.shift(1)) & (bar_idx.shift(1) >= 0)
    session_ends_prev_bar = next_session_starts.shift(-0)  # placeholder, replaced below

    # Enfoque simple y causal: salimos obligatoriamente cuando la siguiente barra
    # pertenece a otra sesión. Esto se sabe en el momento de abrir/cerrar la barra
    # siguiente (no de la actual), así que la salida "fin de sesión" se marca en la
    # PRIMERA barra de la nueva sesión (equivalente a cerrar al abrir la nueva sesión,
    # sin mantener posición overnight), usando shift(1) para no mirar al futuro.
    is_new_session_start = (session_id != session_id.shift(1))
    exit_new_session = is_new_session_start.shift(1, fill_value=False) & is_new_session_start

    # Salida por tiempo: hold_bars barras después de la entrada.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    idx_pos = np.arange(n)
    new_session_start_arr = is_new_session_start.to_numpy()

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        # Si antes de llegar a exit_i la sesión termina (empieza una nueva sesión),
        # salimos en esa barra de inicio de nueva sesión en su lugar (sin overnight).
        for j in range(i, exit_i + 1):
            if j > i and new_session_start_arr[j]:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits