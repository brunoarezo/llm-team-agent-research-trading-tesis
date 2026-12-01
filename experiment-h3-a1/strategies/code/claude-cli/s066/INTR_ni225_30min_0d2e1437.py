import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "desv_mult": (0.3, 3.0, "float"),
    "barra_inicio": (3, 12, "int"),
    "hold_max": (2, 12, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_bar_idx(sess_id):
    return sess_id.groupby(sess_id).cumcount()


def indicators(df, atr_periodo, desv_mult, barra_inicio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sess_id = _session_id(df.index)
    bar_idx = _session_bar_idx(sess_id)

    # VWAP de sesión usando solo barras cerradas hasta la actual (típico precio * volumen)
    typical = (high + low + close) / 3.0
    tp_vol = typical * volume
    cum_tp_vol = tp_vol.groupby(sess_id).cumsum()
    cum_vol = volume.groupby(sess_id).cumsum()
    vwap = cum_tp_vol / cum_vol.replace(0, np.nan)

    # ATR de n barras (usando datos ya cerrados, sin desplazamiento futuro)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    desv = (atr / close.replace(0, np.nan)) * desv_mult
    umbral_precio = vwap * (1 - desv)

    dist_vwap = (close - vwap) / vwap.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["vwap_sesion"] = vwap
    out["atr"] = atr
    out["desv"] = desv
    out["umbral_precio"] = umbral_precio
    out["dist_vwap"] = dist_vwap
    out["bar_idx_sesion"] = bar_idx
    return out


def generate_signals(df, atr_periodo, desv_mult, barra_inicio, hold_max):
    ind = indicators(df, atr_periodo, desv_mult, barra_inicio, hold_max)
    close = df["close"]

    sess_id = _session_id(df.index)
    bar_idx = ind["bar_idx_sesion"]

    is_afternoon = bar_idx >= barra_inicio
    below_threshold = close < ind["umbral_precio"]
    valid = ind["vwap_sesion"].notna() & ind["umbral_precio"].notna()

    entries = is_afternoon & below_threshold & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    sess_arr = sess_id.to_numpy()
    close_arr = close.to_numpy()
    vwap_arr = ind["vwap_sesion"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    entry_i = -1
    entry_session = None

    for i in range(n):
        if in_position:
            same_session = sess_arr[i] == entry_session
            bars_held = i - entry_i
            reached_vwap = (
                not np.isnan(vwap_arr[i]) and close_arr[i] >= vwap_arr[i]
            )
            last_bar_of_session = (
                (i == n - 1) or (sess_arr[i + 1] != sess_arr[i])
            )
            should_exit = (
                (not same_session)
                or reached_vwap
                or (bars_held >= hold_max)
                or last_bar_of_session
            )
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_session = None
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_i = i
            entry_session = sess_arr[i]

    entries = entries & (~exits)

    return entries, exits