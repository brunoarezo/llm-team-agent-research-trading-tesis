import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 2.0, "float"),
    "qv_lo": (0.3, 0.7, "float"),
    "hold_sessions": (2, 6, "int"),
    "n_med": (10, 40, "int"),
}

_ANCHOR_HOURS = (12, 16)
_ATR_PERIOD = 20
_QVOL_WINDOW = 250


def _session_id(df):
    dates = df.index.normalize()
    codes, _ = pd.factorize(dates, sort=False)
    return pd.Series(codes, index=df.index)


def indicators(df, k, qv_lo, hold_sessions, n_med):
    hours_arr = np.asarray(df.index.hour)

    # Cierre de la ultima barra de sesion (20:00), propagado hacia adelante solo
    # con informacion ya sellada (nunca usa la barra actual si no es la de 20:00).
    h20_close = df['close'].where(hours_arr == 20)
    prev_session_close = h20_close.ffill()

    raw_disp = df['close'] / prev_session_close - 1.0
    abs_disp = raw_disp.abs()
    volume = df['volume']

    med_disp = pd.Series(np.nan, index=df.index)
    vrel = pd.Series(np.nan, index=df.index)
    vrel_q = pd.Series(np.nan, index=df.index)

    for h in _ANCHOR_HOURS:
        mask = hours_arr == h
        idx_h = df.index[mask]
        if len(idx_h) == 0:
            continue
        sub_abs_disp = abs_disp.loc[idx_h]
        sub_vol = volume.loc[idx_h]

        med_h = sub_abs_disp.rolling(window=n_med, min_periods=n_med).median()
        med_vol_h = sub_vol.rolling(window=n_med, min_periods=n_med).median()
        vrel_h = sub_vol / med_vol_h
        vrel_q_h = vrel_h.rolling(window=_QVOL_WINDOW, min_periods=n_med).quantile(qv_lo)

        med_disp.loc[idx_h] = med_h
        vrel.loc[idx_h] = vrel_h
        vrel_q.loc[idx_h] = vrel_q_h

    # ATR(20) clasico, calculado con informacion hasta el cierre de cada barra.
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - prev_close).abs(),
        (df['low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    out = pd.DataFrame(index=df.index)
    out['disp'] = raw_disp
    out['med_disp'] = med_disp
    out['vrel'] = vrel
    out['vrel_q'] = vrel_q
    out['k_threshold'] = k * med_disp
    out['atr'] = atr
    return out


def generate_signals(df, k, qv_lo, hold_sessions, n_med):
    ind = indicators(df, k, qv_lo, hold_sessions, n_med)
    hours_arr = np.asarray(df.index.hour)
    n = len(df)

    is_anchor = np.isin(hours_arr, _ANCHOR_HOURS)
    cond_disp = (ind['disp'] >= k * ind['med_disp'])
    cond_vol = (ind['vrel'] > ind['vrel_q'])
    signal_raw = (cond_disp & cond_vol & is_anchor).fillna(False).to_numpy()

    sess_id = _session_id(df).to_numpy()

    # mapa sesion -> posicion de su barra de 20:00 (ultima barra de la sesion)
    exit_bar_of_session = {}
    for i in range(n):
        if hours_arr[i] == 20:
            exit_bar_of_session[sess_id[i]] = i

    # ATR conocido ANTES de que abra la barra de entrada (sin informacion de la propia barra)
    atr_prev = ind['atr'].shift(1).to_numpy()
    close = df['close'].to_numpy()
    open_ = df['open'].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = np.nan
    target_exit_pos = -1
    pending_stop_exit = False

    expected_next_hour = {12: 16, 16: 20}

    for i in range(n):
        if pending_stop_exit:
            exits[i] = True
            in_position = False
            pending_stop_exit = False
            stop_price = np.nan
            target_exit_pos = -1
            continue

        if in_position:
            if i == target_exit_pos:
                exits[i] = True
                in_position = False
                stop_price = np.nan
                target_exit_pos = -1
                continue
            if not math.isnan(stop_price) and close[i] < stop_price:
                pending_stop_exit = True
            continue

        if i == 0:
            continue

        prev_hour = hours_arr[i - 1]
        if (
            signal_raw[i - 1]
            and prev_hour in expected_next_hour
            and hours_arr[i] == expected_next_hour[prev_hour]
            and sess_id[i] == sess_id[i - 1]
        ):
            atr_entry = atr_prev[i]
            if math.isnan(atr_entry):
                continue
            target_sess = sess_id[i - 1] + hold_sessions
            exit_pos = exit_bar_of_session.get(target_sess, -1)
            if exit_pos > i:
                entries[i] = True
                in_position = True
                stop_price = open_[i] - 3.0 * atr_entry
                target_exit_pos = exit_pos

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s