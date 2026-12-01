import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "qr_hi": (0.20, 0.50, "float"),
    "qc_lo": (0.20, 0.65, "float"),
    "hold_sessions": (1, 3, "int"),
    "s_atr": (1.5, 4.5, "float"),
}

_QR_LO = 0.15  # piso constante del tramo nocturno
_BARS_PER_SESSION = 6  # bloques 00,04,08,12,16,20


def _atr20(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(20, min_periods=20).mean()


def _session_values(df, qr_hi, qc_lo):
    """Calcula r_on, r_cash y sus cuantiles rodantes (250 obs), solo
    definidos en las barras de las 12:00, y los devuelve reindexados
    (ffill) sobre todo df, sin usar informacion futura."""
    close = df["close"]
    hour = df.index.hour
    mask12 = hour == 12

    close_m4 = close.shift(4)  # cierre 20:00 de la sesion anterior
    close_m6 = close.shift(6)  # cierre 12:00 de la sesion anterior

    r_on_full = pd.Series(np.nan, index=df.index)
    r_cash_full = pd.Series(np.nan, index=df.index)

    r_on_full[mask12] = (close[mask12] / close_m4[mask12]) - 1.0
    r_cash_full[mask12] = (close_m4[mask12] / close_m6[mask12]) - 1.0

    r_on_sessions = r_on_full[mask12]
    r_cash_sessions = r_cash_full[mask12]

    q_lo15_sessions = r_on_sessions.rolling(250, min_periods=50).quantile(_QR_LO)
    q_hi_sessions = r_on_sessions.rolling(250, min_periods=50).quantile(qr_hi)
    qc_lo_sessions = r_cash_sessions.rolling(250, min_periods=50).quantile(qc_lo)

    def _spread(sub, full_index):
        out = pd.Series(np.nan, index=full_index)
        out.loc[sub.index] = sub.values
        return out.ffill()

    r_on_ff = _spread(r_on_sessions, df.index)
    r_cash_ff = _spread(r_cash_sessions, df.index)
    q_lo15_ff = _spread(q_lo15_sessions, df.index)
    q_hi_ff = _spread(q_hi_sessions, df.index)
    qc_lo_ff = _spread(qc_lo_sessions, df.index)

    return r_on_ff, r_cash_ff, q_lo15_ff, q_hi_ff, qc_lo_ff


def indicators(df, qr_hi, qc_lo, hold_sessions, s_atr):
    r_on_ff, r_cash_ff, q_lo15_ff, q_hi_ff, qc_lo_ff = _session_values(
        df, qr_hi, qc_lo
    )
    atr20 = _atr20(df)

    out = pd.DataFrame(index=df.index)
    out["r_on"] = r_on_ff
    out["r_cash"] = r_cash_ff
    out["r_on_q_lo15"] = q_lo15_ff
    out["r_on_q_hi"] = q_hi_ff
    out["r_cash_q_lo"] = qc_lo_ff
    out["atr20"] = atr20
    out["stop_offset"] = s_atr * atr20
    out["hold_bars"] = float(_BARS_PER_SESSION * hold_sessions + 1)
    return out


def generate_signals(df, qr_hi, qc_lo, hold_sessions, s_atr):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    if n == 0:
        return entries, exits

    r_on_ff, r_cash_ff, q_lo15_ff, q_hi_ff, qc_lo_ff = _session_values(
        df, qr_hi, qc_lo
    )
    atr20 = _atr20(df)

    hours = df.index.hour.values
    weekday = df.index.dayofweek.values  # Mon=0 ... Sun=6
    open_ = df["open"].values
    close_ = df["close"].values

    r_on_v = r_on_ff.values
    r_cash_v = r_cash_ff.values
    q_lo15_v = q_lo15_ff.values
    q_hi_v = q_hi_ff.values
    qc_lo_v = qc_lo_ff.values
    atr_v = atr20.values

    valid = (
        ~np.isnan(r_on_v)
        & ~np.isnan(r_cash_v)
        & ~np.isnan(q_lo15_v)
        & ~np.isnan(q_hi_v)
        & ~np.isnan(qc_lo_v)
        & ~np.isnan(atr_v)
    )

    is_tue_fri = (weekday >= 1) & (weekday <= 4)
    is_16 = hours == 16

    entry_cond = (
        is_16
        & is_tue_fri
        & valid
        & (r_on_v > q_lo15_v)
        & (r_on_v < q_hi_v)
        & (r_cash_v > qc_lo_v)
    )

    offset = _BARS_PER_SESSION * hold_sessions + 1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    stop_level = None
    exit_planned_idx = -1

    i = 0
    while i < n:
        if not in_position:
            if entry_cond[i]:
                in_position = True
                entries_arr[i] = True
                entry_price = open_[i]
                stop_level = entry_price - s_atr * atr_v[i]
                exit_planned_idx = min(i + offset, n - 1)
        else:
            exited_here = False
            # evaluacion de stop solo al cierre de bloques 16:00 / 20:00,
            # antes del vencimiento, ejecucion en apertura de la barra siguiente
            if hours[i] in (16, 20) and i < exit_planned_idx:
                if close_[i] < stop_level:
                    exec_idx = i + 1
                    if exec_idx < n and hours[exec_idx] == 0:
                        exec_idx += 1  # nunca se liquida en la barra de las 00:00
                    if exec_idx < n:
                        exits_arr[exec_idx] = True
                        in_position = False
                        exited_here = True
                        i = exec_idx
            if not exited_here and i == exit_planned_idx:
                exec_idx = i
                if hours[exec_idx] == 0:
                    exec_idx = min(i + 1, n - 1)
                exits_arr[exec_idx] = True
                in_position = False
        i += 1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits