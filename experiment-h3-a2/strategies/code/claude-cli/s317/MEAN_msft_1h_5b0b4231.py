import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.002, 0.02, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _session_ids(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_min, ma_n, hold_bars, stop_atr, atr_n):
    session = _session_ids(df.index)

    # Precio de apertura y cierre de cada sesion, y bandera de primera barra
    session_open = df.groupby(session)["open"].transform("first")
    session_close = df.groupby(session)["close"].transform("last")
    is_first_bar = session != session.shift(1)

    # Cierre de la sesion previa completa (dato conocido antes de que abra la sesion actual)
    daily_close = df.groupby(session)["close"].last()
    prev_session_close = daily_close.shift(1)
    prev_close_aligned = session.map(prev_session_close)

    # SMA de cierres diarios (usando solo cierres de sesiones ya completadas)
    sma_daily = daily_close.rolling(ma_n, min_periods=ma_n).mean()
    sma_shifted = sma_daily.shift(1)  # valor conocido al abrir la sesion actual
    sma_aligned = session.map(sma_shifted)

    # Gap de apertura de la primera barra respecto al cierre de la sesion previa
    gap_pct = session_open / prev_close_aligned - 1.0

    # Minimo de la primera barra de la sesion, propagado durante la sesion
    first_bar_low = df["low"].where(is_first_bar).groupby(session).transform("first")
    first_bar_close = df["close"].where(is_first_bar).groupby(session).transform("first")

    # ATR(14) clasico
    prev_close_bar = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close_bar).abs(),
        (df["low"] - prev_close_bar).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Contador de barras dentro de la sesion (0 en la primera barra)
    bar_in_session = df.groupby(session).cumcount()

    out = pd.DataFrame(index=df.index)
    out["gap_pct"] = gap_pct
    out["prev_session_close"] = prev_close_aligned
    out["sma_daily_shifted"] = sma_aligned
    out["first_bar_low"] = first_bar_low
    out["first_bar_close"] = first_bar_close
    out["is_first_bar"] = is_first_bar.astype(float)
    out["atr"] = atr
    out["bar_in_session"] = bar_in_session.astype(float)
    return out


def generate_signals(df, gap_min, ma_n, hold_bars, stop_atr, atr_n):
    ind = indicators(df, gap_min, ma_n, hold_bars, stop_atr, atr_n)

    is_first_bar = ind["is_first_bar"] > 0.5

    # Condiciones de entrada, evaluadas solo en la primera barra de la sesion
    gap_condition = ind["gap_pct"] < -gap_min
    gap_stopped_widening = ind["first_bar_close"] >= ind["first_bar_low"]
    trend_condition = ind["prev_session_close"] > ind["sma_daily_shifted"]

    entry_condition = is_first_bar & gap_condition & gap_stopped_widening & trend_condition
    entry_condition = entry_condition.fillna(False)

    entries = entry_condition.copy()
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    close = df["close"].to_numpy()
    prev_session_close = ind["prev_session_close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for start_pos in entry_positions:
        entry_price = close[start_pos]
        atr_at_entry = atr_vals[start_pos]
        if np.isnan(atr_at_entry):
            entries.iloc[start_pos] = False
            continue
        stop_level = entry_price - stop_atr * atr_at_entry
        target_close = prev_session_close[start_pos]

        exit_pos = None
        max_pos = min(start_pos + hold_bars, n - 1)
        for pos in range(start_pos + 1, max_pos + 1):
            price = close[pos]
            if not np.isnan(target_close) and price > target_close:
                exit_pos = pos
                break
            if price < stop_level:
                exit_pos = pos
                break
        if exit_pos is None:
            exit_pos = max_pos

        if exit_pos > start_pos:
            exits.iloc[exit_pos] = True
        elif exit_pos == start_pos:
            # No hay barras siguientes disponibles: no se puede cerrar la operacion
            entries.iloc[start_pos] = False

    return entries, exits