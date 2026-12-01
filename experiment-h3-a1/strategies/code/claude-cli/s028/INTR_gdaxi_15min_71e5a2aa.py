import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_des": (0.5, 3.0, "float"),
    "vent_min": (15, 120, "int"),
    "hold_bars": (4, 40, "int"),
}


def _session_open_and_atr(df, n_atr):
    idx = df.index
    time_minutes = idx.hour * 60 + idx.minute
    day = idx.normalize()

    session_start_min = 8 * 60  # 08:00

    in_session = pd.Series(time_minutes >= session_start_min, index=idx)
    session_rank = in_session.groupby(day).cumsum()
    is_first_session_bar = in_session & (session_rank == 1)

    # Apertura de la sesión europea (primera barra >= 08:00), congelada y
    # propagada hacia adelante durante el resto del día.
    session_open = df["open"].where(is_first_session_bar)
    session_open = session_open.groupby(day).ffill()

    # ATR(n_atr) causal, barra a barra, sin usar información futura.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # ATR congelado con el último valor disponible ANTES del inicio de sesión
    # (shift(1) evaluado justo en la primera barra de sesión) y propagado
    # durante el resto del día, sin recalcularse con barras de la sesión.
    atr_pre_session = atr.shift(1).where(is_first_session_bar)
    atr_session = atr_pre_session.groupby(day).ffill()

    return session_open, atr_session


def indicators(df, n_atr, k_des, vent_min, hold_bars):
    session_open, atr_session = _session_open_and_atr(df, n_atr)

    distancia_atr = (session_open - df["close"]) / atr_session
    nivel_entrada = session_open - k_des * atr_session

    out = pd.DataFrame(
        {
            "session_open": session_open,
            "atr_session": atr_session,
            "distancia_atr": distancia_atr,
            "nivel_entrada": nivel_entrada,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_des, vent_min, hold_bars):
    ind = indicators(df, n_atr, k_des, vent_min, hold_bars)

    idx = df.index
    time_minutes = (idx.hour * 60 + idx.minute).values
    close = df["close"].values
    session_open = ind["session_open"].values
    atr_session = ind["atr_session"].values

    entry_start = 8 * 60 + 15            # 08:15
    entry_end = entry_start + vent_min   # 08:15 + vent_min
    cash_close = 17 * 60 + 30            # 17:30 cierre de contado
    last_slot_start = cash_close - 15    # última barra de 15min antes del cierre

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        so = session_open[i]
        atrv = atr_session[i]
        t = time_minutes[i]
        c = close[i]

        if in_position:
            bars_in_trade += 1
            back_to_open = (not np.isnan(so)) and (c >= so)
            time_exit = bars_in_trade >= hold_bars
            session_end = t >= last_slot_start
            if back_to_open or time_exit or session_end:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if np.isnan(so) or np.isnan(atrv):
            continue

        in_window = (t >= entry_start) and (t <= entry_end)
        if not in_window:
            continue

        displaced_down = c < (so - k_des * atrv)
        if displaced_down:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s