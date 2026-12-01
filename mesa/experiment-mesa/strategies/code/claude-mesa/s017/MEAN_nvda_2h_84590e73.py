import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_sweep": (0.0, 1.3, "float"),
    "w_sigma": (20, 300, "int"),
    "f_target": (0.5, 3.0, "float"),
}

_SESSION_HOURS = [14, 16, 18, 20, 22]
_TRADE_HOURS = [16, 18, 20]


def _session_date(ts):
    # Sesion de broker: desde las 14:00 (premercado) hasta las 22:00.
    # Cualquier barra con hora en _SESSION_HOURS pertenece a la sesion de ese
    # dia natural; si la hora es anterior a 14:00 se asigna al dia anterior
    # (no deberia ocurrir en este timeframe, pero se cubre por seguridad).
    hour = ts.hour
    if hour < 14:
        return (ts - pd.Timedelta(days=1)).normalize()
    return ts.normalize()


def _prepare_session_fields(df):
    idx = df.index
    hours = idx.hour
    session_id = pd.Series(idx, index=idx).apply(_session_date)
    is_operable = pd.Series(hours, index=idx).isin(_SESSION_HOURS)
    return session_id, is_operable


def _session_prev_low(df, session_id, is_operable):
    # prev_low: minimo de los low de todas las barras operables de la sesion
    # de broker ANTERIOR, disponible antes de la apertura de la sesion actual.
    low_op = df["low"].where(is_operable)
    tmp = pd.DataFrame({"session_id": session_id, "low": low_op})
    session_min = tmp.groupby("session_id")["low"].min()
    # mapear sesion -> minimo de la sesion anterior (shift de las sesiones,
    # no de las barras: usa solo informacion ya cerrada)
    ordered_sessions = session_min.index.sort_values()
    prev_map = session_min.reindex(ordered_sessions).shift(1)
    prev_low_by_session = session_id.map(prev_map)
    return prev_low_by_session


def _session_sigma(df, session_id, is_operable, w_sigma):
    # Retornos cierre a cierre SOLO entre barras consecutivas de una misma
    # sesion operable, para que el salto nocturno no contamine la escala.
    close = df["close"]
    ret = close.pct_change()
    same_session = session_id == session_id.shift(1)
    both_operable = is_operable & is_operable.shift(1).fillna(False)
    valid_ret = ret.where(same_session & both_operable)
    sigma = valid_ret.rolling(window=w_sigma, min_periods=max(5, w_sigma // 4)).std()
    # sigma usa solo retornos ya cerrados hasta la barra actual (rolling
    # estandar, sin center), por lo que no incorpora informacion futura.
    return sigma.shift(1)  # sigma conocida ANTES del cierre de la barra actual


def indicators(df, k_sweep, w_sigma, f_target):
    session_id, is_operable = _prepare_session_fields(df)
    prev_low = _session_prev_low(df, session_id, is_operable)
    sigma = _session_sigma(df, session_id, is_operable, w_sigma)

    threshold = prev_low * (1.0 - k_sweep * sigma)
    sweep_range = df["high"] - df["low"]

    out = pd.DataFrame(index=df.index)
    out["session_id"] = session_id
    out["is_operable"] = is_operable.astype(float)
    out["prev_low"] = prev_low
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["sweep_depth"] = prev_low - df["low"]
    out["sweep_range"] = sweep_range
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, k_sweep, w_sigma, f_target):
    ind = indicators(df, k_sweep, w_sigma, f_target)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hours = df.index.hour.values
    is_trade_hour = np.isin(hours, _TRADE_HOURS)
    is_close_hour = hours == 22

    low = df["low"].values
    high = df["high"].values
    close = df["close"].values
    prev_low = ind["prev_low"].values
    threshold = ind["threshold"].values
    sweep_range = ind["sweep_range"].values
    session_id = ind["session_id"].values

    in_position = False
    entry_price = np.nan
    entry_target = np.nan
    entry_session = None
    just_closed_idx = -1

    for i in range(n):
        if in_position:
            # Salida por objetivo: cierre alcanza o supera entrada + f_target*rango de barrido
            hit_target = close[i] >= entry_target
            # Salida obligatoria: ultima barra operable de la sesion (22:00) o
            # cambio de sesion (nunca pasa la posicion a la sesion siguiente)
            session_changed = session_id[i] != entry_session
            force_close = is_close_hour[i] or session_changed

            if hit_target or force_close:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_target = np.nan
                entry_session = None
                just_closed_idx = i
                # si el cierre forzado fue por cambio de sesion, la barra
                # actual podria habilitar una nueva entrada mas abajo
                if session_changed and not force_close_only_was_hour22(is_close_hour, i):
                    pass
            # no se evalua entrada nueva en la misma barra en que se mantiene posicion
            continue

        # sin posicion: evaluar entrada
        if not is_trade_hour[i]:
            continue
        if just_closed_idx == i:
            # no se reentra en la misma barra en que se cerro una posicion
            continue
        pl = prev_low[i]
        th = threshold[i]
        if np.isnan(pl) or np.isnan(th):
            continue
        sweep_cond = low[i] <= th
        recover_cond = close[i] > pl
        if sweep_cond and recover_cond:
            rng = sweep_range[i]
            if np.isnan(rng) or rng <= 0:
                continue
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            entry_target = entry_price + f_target * rng
            entry_session = session_id[i]

    return entries, exits


def force_close_only_was_hour22(is_close_hour, i):
    return bool(is_close_hour[i])