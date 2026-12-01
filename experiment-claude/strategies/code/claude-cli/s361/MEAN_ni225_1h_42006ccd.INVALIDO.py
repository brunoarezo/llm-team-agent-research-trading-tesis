import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_gap": (0.1, 1.5, "float"),
    "hold_bars": (1, 4, "int"),
    "barras_sesion": (4, 8, "int"),
}


def _session_id(df):
    # Identifica sesiones por cambio de día de calendario del índice.
    return df.index.normalize()


def indicators(df, n_atr, umbral_gap, hold_bars, barras_sesion):
    sess = _session_id(df)
    sess_change = sess != sess.to_series().shift(1).values
    sess_change = pd.Series(sess_change, index=df.index)

    bar_in_session = sess_change.groupby(sess).cumsum()
    # bar_in_session no sirve directo; calculamos posición dentro de la sesión
    pos_in_session = df.groupby(sess).cumcount() + 1  # 1-indexado

    # Cierre de la última barra de la sesión previa, visible solo al llegar
    # a la primera barra de la sesión actual (no usa información futura:
    # el cierre de la sesión previa ya ocurrió).
    prev_session_close = df["close"].shift(1)
    prev_session_close = prev_session_close.where(pos_in_session == 1)
    prev_session_close = prev_session_close.ffill()

    gap = df["open"] - prev_session_close
    gap = gap.where(pos_in_session == 1)

    rng = (df["high"] - df["low"])
    atr = rng.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    gap_norm = gap / atr

    first_bar_bullish = (df["close"] > df["open"]) & (pos_in_session == 1)

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session
    out["prev_session_close"] = prev_session_close
    out["gap"] = gap
    out["atr"] = atr
    out["gap_norm"] = gap_norm
    out["first_bar_bullish"] = first_bar_bullish.astype(float)
    out["barras_sesion_param"] = float(barras_sesion)
    return out


def generate_signals(df, n_atr, umbral_gap, hold_bars, barras_sesion):
    ind = indicators(df, n_atr, umbral_gap, hold_bars, barras_sesion)

    sess = _session_id(df)
    pos_in_session = ind["pos_in_session"]

    gap_condition = ind["gap_norm"] < -umbral_gap
    absorption = ind["first_bar_bullish"] > 0.5
    is_first_bar = pos_in_session == 1

    entry_signal = is_first_bar & gap_condition & absorption & ind["atr"].notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Tamaño máximo de sesión (en barras) observado en los datos, usado solo
    # para acotar bucles; barras_sesion limita cuántas barras de la sesión
    # se consideran "dentro de sesión" para forzar el cierre si la sesión
    # es más corta que hold_bars.
    sess_sizes = df.groupby(sess).size()

    entry_idx_list = np.where(entry_signal.values)[0]
    n = len(df)
    sess_values = sess.values

    last_exit_covered = -1
    for i in entry_idx_list:
        if i <= last_exit_covered:
            # ya cubierto por una salida pendiente de una entrada anterior
            continue
        entries.iloc[i] = True
        current_sess = sess_values[i]

        # límite por barras_sesion: no mirar más allá de barras_sesion barras
        # desde el inicio de la sesión actual.
        sess_start = i - (pos_in_session.iloc[i] - 1)
        sess_cap_idx = sess_start + barras_sesion - 1

        # índice objetivo de salida por hold_bars
        exit_idx = i + hold_bars

        # límite por fin de sesión real (misma sesión)
        j = exit_idx
        max_idx_same_session = i
        k = i
        while k + 1 < n and sess_values[k + 1] == current_sess:
            k += 1
        max_idx_same_session = k

        final_exit_idx = min(exit_idx, max_idx_same_session, sess_cap_idx)
        final_exit_idx = max(final_exit_idx, i)  # al menos la misma barra

        if final_exit_idx >= n:
            final_exit_idx = n - 1

        exits.iloc[final_exit_idx] = True
        last_exit_covered = final_exit_idx

    return entries, exits