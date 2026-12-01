import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_bars": (1, 8, "int"),
    "gap_min": (0.3, 2.5, "float"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (4, 16, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def _session_id(index):
    # Identifica cada sesión de trading como el día calendario de la barra.
    return pd.Series(index.date, index=index)


def _atr(df, n_atr=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n_atr, min_periods=n_atr).mean()


def indicators(df, k_bars, gap_min, ma_len, hold_bars, take_atr):
    n_atr = 14
    close = df["close"]
    open_ = df["open"]

    atr = _atr(df, n_atr)

    session = _session_id(df.index)
    is_new_session = session.ne(session.shift(1))
    is_new_session.iloc[0] = True

    # Posición de la barra dentro de su sesión (0 = primera barra de la sesión).
    bar_pos = is_new_session.astype(int)
    bar_pos = bar_pos.groupby((is_new_session).cumsum()).cumcount()

    # Cierre y ma de la sesión anterior, disponibles solo desde el cierre de la
    # última barra de dicha sesión (sin adelantar información).
    prev_session_close = close.where(is_new_session.shift(-1).fillna(False).infer_objects(copy=False) == False, np.nan)
    # Construcción explícita sin usar shift(-1): tomamos el close en la última
    # barra de cada sesión y lo propagamos hacia adelante (ffill), lo cual
    # solo usa información pasada respecto a la barra donde se consume.
    last_bar_of_session = is_new_session.shift(-1)
    last_bar_of_session = last_bar_of_session.fillna(True)  # última barra del df también cierra sesión
    session_last_close = close.where(last_bar_of_session, np.nan).ffill()
    # Al llegar a la primera barra de una nueva sesión, session_last_close
    # (tras el ffill) ya refleja el cierre de la sesión ANTERIOR, porque el
    # valor de la sesión actual aún no se ha marcado como "última barra".
    prev_session_close = session_last_close.shift(1)

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    prev_session_ma = ma.shift(1).where(last_bar_of_session.shift(1).fillna(False), np.nan).ffill().shift(1)
    # Simplificación robusta: ma evaluada en el cierre de la sesión anterior,
    # propagada igual que el close anterior.
    ma_last = ma.where(last_bar_of_session, np.nan).ffill()
    prev_session_ma = ma_last.shift(1)

    # Open de la primera barra de la sesión actual, propagado hacia adelante
    # dentro de la sesión (solo pasado dentro de la sesión en curso).
    session_open = open_.where(is_new_session, np.nan).ffill()

    atr_at_open = atr.where(is_new_session, np.nan).ffill()

    gap = (session_open - prev_session_close) / atr_at_open.replace(0, np.nan)

    structural_ok = (prev_session_close > prev_session_ma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_pos"] = bar_pos.values
    out["prev_session_close"] = prev_session_close
    out["prev_session_ma"] = prev_session_ma
    out["session_open"] = session_open
    out["gap"] = gap
    out["structural_ok"] = structural_ok
    return out


def generate_signals(df, k_bars, gap_min, ma_len, hold_bars, take_atr):
    ind = indicators(df, k_bars, gap_min, ma_len, hold_bars, take_atr)
    close = df["close"]

    gap = ind["gap"]
    structural_ok = ind["structural_ok"] > 0.5
    bar_pos = ind["bar_pos"]

    entry_trigger = (bar_pos == k_bars) & (gap < -gap_min) & structural_ok
    entry_trigger = entry_trigger.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = close.values
    atr_vals = ind["atr"].values
    trigger_vals = entry_trigger.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                recovered = (close_vals[i] - entry_price) >= take_atr * entry_atr
            if recovered or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if trigger_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits