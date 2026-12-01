import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_k": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _daily_atr(df, atr_n, sess_id):
    # Agrega a diario usando solo barras ya cerradas (sin la barra actual del día en curso incompleto,
    # pero como trabajamos con barras ya materializadas en el df histórico esto es seguro: cada fila
    # usada para formar el día ya cerró).
    daily_high = df["high"].groupby(sess_id).max()
    daily_low = df["low"].groupby(sess_id).min()
    daily_close = df["close"].groupby(sess_id).last()
    daily_open = df["open"].groupby(sess_id).first()

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return daily_open, daily_close, atr


def indicators(df, gap_k, atr_n, hold_bars):
    sess_id = _session_id(df.index)
    daily_open, daily_close, daily_atr = _daily_atr(df, atr_n, sess_id)

    # prev_close_sess y atr_sess: valores calculados con días ANTERIORES al día en curso,
    # mapeados (shift(1) ya aplicado dentro de _daily_atr para atr vía prev_close) a cada barra.
    prev_close_by_day = daily_close.shift(1)
    atr_by_day = daily_atr.shift(1)  # ATR calculado con días estrictamente previos al día actual

    prev_close_sess = sess_id.map(prev_close_by_day)
    atr_sess = sess_id.map(atr_by_day)
    day_open_sess = sess_id.map(daily_open)

    prev_close_sess.index = df.index
    atr_sess.index = df.index
    day_open_sess.index = df.index

    # Posición ordinal de la barra dentro de su sesión (0 = primera barra del día)
    bar_pos = sess_id.groupby(sess_id).cumcount()
    bar_pos.index = df.index

    # Número total de barras de la sesión, conocido solo retrospectivamente por sesión completa;
    # para no usar info futura dentro del día en curso, usamos el conteo de barras del día ANTERIOR
    # como estimador de cuántas barras tiene una sesión típica (dato ya cerrado).
    bars_per_day = sess_id.groupby(sess_id).size()
    bars_per_day_prev = bars_per_day.shift(1)
    bars_per_day_sess = sess_id.map(bars_per_day_prev)
    bars_per_day_sess.index = df.index

    gap_distance = day_open_sess - prev_close_sess
    gap_threshold = gap_k * atr_sess

    out = pd.DataFrame(index=df.index)
    out["prev_close_sess"] = prev_close_sess
    out["atr_sess"] = atr_sess
    out["day_open_sess"] = day_open_sess
    out["gap_distance"] = gap_distance
    out["gap_threshold"] = gap_threshold
    out["bar_pos"] = bar_pos
    out["bars_per_day_sess"] = bars_per_day_sess
    out["close_vs_prevclose"] = df["close"] - prev_close_sess
    return out


def generate_signals(df, gap_k, atr_n, hold_bars):
    ind = indicators(df, gap_k, atr_n, hold_bars)

    is_first_bar = ind["bar_pos"] == 0
    has_valid_atr = ind["atr_sess"].notna() & (ind["atr_sess"] > 0)
    is_bearish_gap = ind["gap_distance"] < -(ind["gap_threshold"])
    bar_absorbed = df["close"] > df["open"]

    entry_condition = is_first_bar & has_valid_atr & is_bearish_gap & bar_absorbed

    entries = entry_condition.fillna(False)
    exits = pd.Series(False, index=df.index)

    # Usamos bars_per_day_sess (conteo del día anterior, dato ya cerrado) como estimador del
    # número de barras de la sesión en curso, para determinar la "última barra" sin mirar
    # al futuro del día actual.
    bars_per_day_est = ind["bars_per_day_sess"].fillna(ind["bars_per_day_sess"].median())
    is_last_bar_est = ind["bar_pos"] >= (bars_per_day_est - 1)

    gap_closed = df["close"] > ind["prev_close_sess"]

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        exit_pos = None
        for offset in range(1, hold_bars + 1):
            idx = pos + offset
            if idx >= n:
                exit_pos = min(pos + 1, n - 1)
                break
            if bool(gap_closed.iloc[idx]) or bool(is_last_bar_est.iloc[idx]):
                exit_pos = idx
                break
        if exit_pos is None:
            exit_pos = min(pos + hold_bars, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits