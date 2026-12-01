import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_umbral": (0.1, 1.0, "float"),   # umbral de hueco normalizado por ATR diario
    "atr_n": (5, 30, "int"),             # ventana (en sesiones) del ATR diario
    "hold_bars": (1, 10, "int"),         # barras máximas en posición
    "recover_frac": (0.1, 0.9, "float"), # fracción del hueco que debe recuperarse para salir antes
    "low_frac": (0.0, 0.6, "float"),     # posición mínima del cierre dentro del rango de la barra de entrada
}


def _session_id(df):
    """Detecta el inicio de cada sesión japonesa por salto en el índice temporal."""
    idx = pd.Series(df.index, index=df.index)
    dt = idx.diff()
    deltas = dt.dropna()
    if len(deltas) > 0:
        median_dt = deltas.median()
        if pd.isna(median_dt) or median_dt <= pd.Timedelta(0):
            median_dt = pd.Timedelta(hours=1)
    else:
        median_dt = pd.Timedelta(hours=1)

    is_new_session = dt > (median_dt * 1.5)
    is_new_session = is_new_session.fillna(False)
    if len(is_new_session) > 0:
        is_new_session.iloc[0] = True

    session_id = is_new_session.cumsum()
    return is_new_session.astype(bool), session_id


def _compute_core(df, atr_n):
    is_new_session, session_id = _session_id(df)

    prev_close = df["close"].shift(1)
    gap_log = np.log(df["open"]) - np.log(prev_close)
    gap_price = df["open"] - prev_close

    grp = df.groupby(session_id, sort=False)
    daily_open = grp["open"].first()
    daily_high = grp["high"].max()
    daily_low = grp["low"].min()
    daily_close = grp["close"].last()

    daily_prev_close = daily_close.shift(1)
    tr1 = np.log(daily_high) - np.log(daily_low)
    tr2 = (np.log(daily_high) - np.log(daily_prev_close)).abs()
    tr3 = (np.log(daily_low) - np.log(daily_prev_close)).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    n = max(int(atr_n), 1)
    daily_atr = daily_tr.rolling(n, min_periods=n).mean()
    # se usa el ATR conocido ANTES del inicio de la sesión actual (excluye la sesión en curso)
    daily_atr_shifted = daily_atr.shift(1)

    atr_log = session_id.map(daily_atr_shifted)

    rng = df["high"] - df["low"]
    bar_pos = np.where(rng > 0, (df["close"] - df["low"]) / rng.replace(0, np.nan), 0.5)
    bar_pos = pd.Series(bar_pos, index=df.index).fillna(0.5)

    g = gap_log / atr_log.replace(0, np.nan)

    return {
        "is_new_session": is_new_session,
        "session_id": session_id,
        "prev_close": prev_close,
        "gap_log": gap_log,
        "gap_price": gap_price,
        "atr_log": atr_log,
        "g": g,
        "bar_pos": bar_pos,
    }


def indicators(df, gap_umbral, atr_n, hold_bars, recover_frac, low_frac):
    core = _compute_core(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["is_new_session"] = core["is_new_session"].astype(float)
    out["gap_log"] = core["gap_log"]
    out["atr_log"] = core["atr_log"]
    out["g"] = core["g"]
    out["bar_pos"] = core["bar_pos"]
    return out


def generate_signals(df, gap_umbral, atr_n, hold_bars, recover_frac, low_frac):
    core = _compute_core(df, atr_n)

    is_new_session = core["is_new_session"]
    g = core["g"]
    bar_pos = core["bar_pos"]
    prev_close = core["prev_close"]
    gap_price = core["gap_price"]

    entry_cond = (
        is_new_session
        & g.notna()
        & (g <= -float(gap_umbral))
        & (bar_pos > float(low_frac))
    )
    entry_cond = entry_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    entries[entry_cond] = True

    close_vals = df["close"].to_numpy()
    prev_close_vals = prev_close.to_numpy()
    gap_price_vals = gap_price.to_numpy()
    n = len(df)

    exits_arr = np.zeros(n, dtype=bool)
    hold = max(int(hold_bars), 1)
    rec_frac = float(recover_frac)

    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        pc = prev_close_vals[pos]
        gp = gap_price_vals[pos]
        if pd.isna(pc) or pd.isna(gp):
            target = np.inf
        else:
            target = pc - (1.0 - rec_frac) * abs(gp)

        limit = min(pos + hold, n - 1)
        exit_pos = limit
        for j in range(pos + 1, limit + 1):
            if close_vals[j] >= target:
                exit_pos = j
                break
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits