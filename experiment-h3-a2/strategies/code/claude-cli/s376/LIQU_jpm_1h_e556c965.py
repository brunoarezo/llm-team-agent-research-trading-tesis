import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "hold_barras": (1, 5, "int"),
    "barras_por_sesion": (4, 10, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, ventana_atr, umbral_debilidad, hold_barras, barras_por_sesion):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    sess = _session_id(df.index)
    sess_change = sess.ne(sess.shift(1))
    sess_group = sess_change.cumsum()

    # ATR diario (sobre barras ya cerradas), calculado con true range intrabarra
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    # open de la primera barra de cada sesion, propagado hacia adelante dentro de la sesion
    first_open = open_.groupby(sess_group).transform("first")

    # posicion de la barra dentro de la sesion (0-indexed)
    bar_pos = df.groupby(sess_group).cumcount()

    # ultima barra observada hasta ahora dentro de cada sesion (solo con datos ya cerrados)
    n_bars_seen = df.groupby(sess_group).cumcount() + 1
    is_last_bar_of_session = bar_pos == (barras_por_sesion - 1)

    # retorno intradia de la sesion en curso, usando el close actual (de la barra ya cerrada)
    # frente al open de la primera barra de esa misma sesion
    intraday_return = close - first_open

    # umbral de debilidad en unidades de precio
    weak_threshold = -umbral_debilidad * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["first_open_sesion"] = first_open
    out["intraday_return"] = intraday_return
    out["weak_threshold"] = weak_threshold
    out["is_last_bar_of_session"] = is_last_bar_of_session.astype(float)
    out["bar_pos_en_sesion"] = bar_pos.astype(float)
    out["sess_group"] = sess_group.astype(float)

    return out


def generate_signals(df, ventana_atr, umbral_debilidad, hold_barras, barras_por_sesion):
    ind = indicators(df, ventana_atr, umbral_debilidad, hold_barras, barras_por_sesion)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_last_bar = ind["is_last_bar_of_session"].astype(bool)
    weak_condition = ind["intraday_return"] < ind["weak_threshold"]

    valid = ind["atr"].notna() & ind["intraday_return"].notna() & ind["weak_threshold"].notna()

    entry_cond = is_last_bar & weak_condition & valid
    entries.loc[entry_cond] = True

    entry_positions = np.flatnonzero(entry_cond.to_numpy())
    exit_positions = entry_positions + hold_barras
    exit_positions = exit_positions[exit_positions < n]

    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    # si la salida calculada excede el largo de la serie, se descarta esa entrada
    if len(exit_positions) < len(entry_positions):
        valid_entries_mask = (entry_positions + hold_barras) < n
        drop_positions = entry_positions[~valid_entries_mask]
        if len(drop_positions) > 0:
            entries.iloc[drop_positions] = False

    return entries, exits