import pandas as pd
import numpy as np

# Longitud fija del ATR causal (no es un parámetro libre: fijar su valor no
# cambia la naturaleza de los dos filtros estructurales que sí se exploran,
# y mantenerlo dentro del máximo de 5 parámetros declarados en PARAM_SPACE).
ATR_LEN = 40

PARAM_SPACE = {
    "barras_rango": (2, 10, "int"),
    "margen_atr": (0.05, 0.8, "float"),
    "dias_tendencia": (5, 50, "int"),
    "min_barras_restantes": (1, 8, "int"),
    "hold": (3, 20, "int"),
}


def _session_id(df):
    # Identificador de sesión europea: una sesión por fecha calendario.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, barras_rango, margen_atr, dias_tendencia, min_barras_restantes, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    sess = _session_id(df)

    pos_in_sess = sess.groupby(sess).cumcount()
    sess_size = sess.groupby(sess).transform("size")
    bars_remaining = sess_size - pos_in_sess - 1

    # Mínimo del rango de apertura: solo usa las primeras `barras_rango`
    # barras de la sesión, ya cerradas (se aplica solo para posiciones >=
    # barras_rango dentro de la sesión, cuando esas barras ya pasaron).
    min_rango = low.groupby(sess).transform(lambda s: s.head(barras_rango).min())

    # ATR causal (true range sobre barras ya cerradas, media móvil hacia atrás).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_LEN, min_periods=ATR_LEN).mean()

    # Filtro de régimen, construido SOLO con sesiones ya cerradas:
    # cierre de la sesión anterior vs media de cierres de las últimas
    # `dias_tendencia` sesiones anteriores a esa.
    sess_last_close = close.groupby(sess).last().sort_index()
    prev_sess_close = sess_last_close.shift(1)
    mean_prev_closes = sess_last_close.shift(1).rolling(
        dias_tendencia, min_periods=dias_tendencia
    ).mean()
    regime_ok_by_sess = (prev_sess_close > mean_prev_closes)

    regime_ok = sess.map(regime_ok_by_sess).astype(bool)
    prev_close_bar = sess.map(prev_sess_close)
    mean_close_bar = sess.map(mean_prev_closes)

    out = pd.DataFrame(
        {
            "min_rango": min_rango,
            "atr": atr,
            "pos_in_sess": pos_in_sess.astype(float),
            "bars_remaining": bars_remaining.astype(float),
            "prev_sess_close": prev_close_bar,
            "mean_prev_sess_close": mean_close_bar,
            "regime_ok": regime_ok.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, barras_rango, margen_atr, dias_tendencia, min_barras_restantes, hold):
    ind = indicators(df, barras_rango, margen_atr, dias_tendencia, min_barras_restantes, hold)

    sess = _session_id(df)
    sess_size = sess.groupby(sess).transform("size")

    low = df["low"]
    close = df["close"]

    min_rango = ind["min_rango"]
    atr = ind["atr"]
    pos_in_sess = ind["pos_in_sess"]
    bars_remaining = ind["bars_remaining"]
    regime_ok = ind["regime_ok"].fillna(0).astype(bool)

    valid = min_rango.notna() & atr.notna() & regime_ok

    raw_entry = (
        valid
        & (pos_in_sess >= barras_rango)
        & (bars_remaining >= min_barras_restantes)
        & (low < (min_rango - margen_atr * atr))
        & (close > min_rango)
    )

    # Una sola entrada por sesión: la primera barra que cumple.
    first_entry = raw_entry & (raw_entry.groupby(sess).cumsum() == 1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sess_arr = sess.values
    pos_arr = pos_in_sess.values
    sess_size_arr = sess_size.values
    close_arr = close.values
    low_arr = low.values
    atr_arr = atr.values
    first_entry_arr = first_entry.values

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    entry_sess = None

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            stop_price = entry_low - margen_atr * entry_atr
            c = close_arr[i]
            early_exit = (not np.isnan(c)) and (not np.isnan(stop_price)) and (c < stop_price)
            timed_exit = bars_since_entry >= hold
            same_session = sess_arr[i] == entry_sess
            last_bar_of_entry_session = same_session and (pos_arr[i] == sess_size_arr[i] - 1)
            session_moved_on = not same_session

            if early_exit or timed_exit or last_bar_of_entry_session or session_moved_on:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan
                entry_sess = None
        else:
            if first_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_arr[i]
                entry_atr = atr_arr[i]
                entry_sess = sess_arr[i]

    return entries, exits