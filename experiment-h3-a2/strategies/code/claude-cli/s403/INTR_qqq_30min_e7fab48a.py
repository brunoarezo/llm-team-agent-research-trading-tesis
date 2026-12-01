import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (1, 3, "int"),
    "umbral_atr": (0.3, 1.6, "float"),
    "hold_bars": (2, 10, "int"),
}


def _session_id(index):
    return index.normalize()


def _atr(df, periodo=20):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, barra_entrada, umbral_atr, hold_bars):
    close = df["close"]
    volume = df["volume"]
    session = _session_id(df.index)

    bar_in_session = session.to_series(index=df.index).groupby(session).cumcount() if False else None
    # Posicion de barra dentro de la sesion (0 = primera barra del dia)
    pos_in_session = pd.Series(range(len(df)), index=df.index)
    pos_in_session = pos_in_session.groupby(session).rank(method="first").astype(int) - 1

    atr20 = _atr(df, 20)

    # Retorno de la primera barra de cada sesion
    first_bar_open = df["open"].groupby(session).transform("first")
    first_bar_close_val = close.where(pos_in_session == 0)
    first_bar_close = first_bar_close_val.groupby(session).transform(
        lambda s: s.ffill()
    )
    first_bar_return = (first_bar_close - first_bar_open) / first_bar_open

    # ATR vigente al cierre de la primera barra de la sesion (no futuro)
    atr_first_val = atr20.where(pos_in_session == 0)
    atr_first = atr_first_val.groupby(session).transform(lambda s: s.ffill())

    # Volumen de tics de la primera barra de la sesion
    first_bar_vol_val = volume.where(pos_in_session == 0)
    first_bar_volume = first_bar_vol_val.groupby(session).transform(lambda s: s.ffill())

    # Condicion continua: magnitud del retorno negativo expresada en multiplos de ATR
    ret_atr_mult = (-first_bar_return) * first_bar_open / atr_first

    # Volumen relativo de la barra actual respecto a la primera barra de la sesion
    vol_ratio = volume / first_bar_volume

    out = pd.DataFrame(index=df.index)
    out["pos_in_session"] = pos_in_session
    out["first_bar_return"] = first_bar_return
    out["atr_first"] = atr_first
    out["ret_atr_mult"] = ret_atr_mult
    out["first_bar_volume"] = first_bar_volume
    out["vol_ratio"] = vol_ratio
    out["session"] = session
    return out


def generate_signals(df, barra_entrada, umbral_atr, hold_bars):
    ind = indicators(df, barra_entrada, umbral_atr, hold_bars)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pos_in_session = ind["pos_in_session"]
    first_bar_return = ind["first_bar_return"]
    ret_atr_mult = ind["ret_atr_mult"]
    vol_ratio = ind["vol_ratio"]

    cond_entry_bar = pos_in_session == barra_entrada
    cond_neg_return = first_bar_return < 0
    cond_atr_mag = ret_atr_mult >= umbral_atr
    cond_vol_rising = vol_ratio > 1.0

    entry_signal = cond_entry_bar & cond_neg_return & cond_atr_mag & cond_vol_rising
    entries = entry_signal.fillna(False)

    # Salida: tras hold_bars barras desde la entrada o al cierre de la sesion,
    # lo que ocurra primero. Se calcula por posicion absoluta en el DataFrame.
    n = len(df)
    session_arr = ind["session"].values
    entry_positions = np.flatnonzero(entries.values)

    exit_mask = np.zeros(n, dtype=bool)
    for ep in entry_positions:
        sess = session_arr[ep]
        target = ep + hold_bars
        # limite de la sesion: la ultima barra con la misma sesion
        j = ep
        last_in_session = ep
        while j < n and session_arr[j] == sess:
            last_in_session = j
            j += 1
        exit_pos = min(target, last_in_session)
        if exit_pos >= n:
            exit_pos = n - 1
        exit_mask[exit_pos] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits