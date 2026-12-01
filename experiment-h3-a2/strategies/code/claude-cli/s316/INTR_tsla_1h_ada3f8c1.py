import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_apertura": (2, 5, "int"),
    "tramo_entrada": (4, 8, "int"),
    "umbral_fuerza": (0.2, 1.5, "float"),
    "retro_frac": (0.2, 0.7, "float"),
    "barras_sesion": (6, 7, "int"),
}


def _session_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx).astype("string")


def indicators(df, n_apertura, tramo_entrada, umbral_fuerza, retro_frac, barras_sesion):
    close = df["close"]
    open_ = df["open"]

    session = _session_id(df)
    bar_in_session = session.groupby(session).cumcount()

    # ATR horario aproximado, usando solo datos pasados (shift(1) incluido)
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    session_open = open_.groupby(session).transform("first")

    # retorno acumulado del primer tramo (n_apertura barras), calculado con
    # datos observables en cada momento: precio de cierre de la barra n_apertura-1
    # de la sesión respecto a la apertura de la sesion.
    first_leg_return = pd.Series(np.nan, index=df.index)
    first_leg_gain = pd.Series(np.nan, index=df.index)

    for sid, grp_idx in session.groupby(session).groups.items():
        idxs = list(grp_idx)
        n_bars = len(idxs)
        if n_bars <= n_apertura - 1:
            continue
        open_price = open_.loc[idxs[0]]
        close_at_end_first_leg = close.loc[idxs[n_apertura - 1]]
        ret = close_at_end_first_leg - open_price
        # se asigna a partir de la barra n_apertura-1 en adelante (informacion ya disponible)
        for i in idxs[n_apertura - 1:]:
            first_leg_return.loc[i] = ret
            first_leg_gain.loc[i] = ret

    first_leg_strength = first_leg_return / atr

    out = pd.DataFrame(index=df.index)
    out["bar_in_session"] = bar_in_session
    out["session_open"] = session_open
    out["first_leg_return"] = first_leg_return
    out["first_leg_gain"] = first_leg_gain
    out["first_leg_strength"] = first_leg_strength
    out["atr"] = atr
    out["retracement_from_close"] = session_open + first_leg_gain * (1 - retro_frac) - close
    out["close"] = close
    out["open"] = open_
    return out


def generate_signals(df, n_apertura, tramo_entrada, umbral_fuerza, retro_frac, barras_sesion):
    ind = indicators(df, n_apertura, tramo_entrada, umbral_fuerza, retro_frac, barras_sesion)

    session = _session_id(df)
    bar_in_session = ind["bar_in_session"]
    session_open = ind["session_open"]
    first_leg_gain = ind["first_leg_gain"]
    first_leg_strength = ind["first_leg_strength"]
    close = df["close"]
    open_ = df["open"]

    is_entry_bar = bar_in_session == tramo_entrada
    first_leg_bullish = first_leg_strength > umbral_fuerza
    target_retraced_price = session_open + first_leg_gain * (1 - retro_frac)
    has_retraced = close <= target_retraced_price

    entries = is_entry_bar & first_leg_bullish & has_retraced & first_leg_gain.notna()
    entries = entries.fillna(False)

    is_last_bar_session = bar_in_session == (barras_sesion - 1)
    stop_hit = close < session_open

    exits = (is_last_bar_session | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits