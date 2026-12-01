import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 100, "int"),
    "k_mov": (0.5, 3.0, "float"),
    "d_in": (0.0002, 0.004, "float"),
    "conv_frac": (0.2, 1.0, "float"),
    "hold_max": (2, 40, "int"),
}

_BETA_REF = 1.0
_STOP_MULT = 2.0
_SESSION_START_HOUR = 12
_SESSION_END_HOUR = 16


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, n_vol, k_mov, d_in, conv_frac, hold_max):
    a, b, idx = _align(df_a, df_b)

    r_eu = np.log(a["close"] / a["close"].shift(1))
    r_gu = np.log(b["close"] / b["close"].shift(1))

    s = (r_eu + r_gu) / 2.0
    vol_s = s.shift(1).rolling(window=n_vol, min_periods=n_vol).std()
    shock_thresh = k_mov * vol_s
    shock = (s.abs() > shock_thresh) & shock_thresh.notna()

    d = r_gu - _BETA_REF * r_eu

    hour = pd.Series(idx.hour, index=idx)
    session_ok = (hour >= _SESSION_START_HOUR) & (hour < _SESSION_END_HOUR)

    spread_ret = r_eu - r_gu

    out = pd.DataFrame(
        {
            "r_eu": r_eu,
            "r_gu": r_gu,
            "s": s,
            "vol_s": vol_s,
            "shock_thresh": shock_thresh,
            "shock": shock.astype(float),
            "d": d,
            "d_in": pd.Series(d_in, index=idx),
            "spread_ret": spread_ret,
            "session_ok": session_ok.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_vol, k_mov, d_in, conv_frac, hold_max):
    ind = indicators(df_a, df_b, n_vol, k_mov, d_in, conv_frac, hold_max)
    idx = ind.index
    n = len(idx)

    s = ind["s"].to_numpy()
    shock_thresh = ind["shock_thresh"].to_numpy()
    d = ind["d"].to_numpy()
    session_ok = ind["session_ok"].to_numpy()
    spread_ret = ind["spread_ret"].to_numpy()

    entries_largo = np.zeros(n, dtype=bool)
    exits_largo = np.zeros(n, dtype=bool)
    entries_corto = np.zeros(n, dtype=bool)
    exits_corto = np.zeros(n, dtype=bool)

    position = 0
    entry_d = 0.0
    bars_held = 0
    fav_cum = 0.0
    stop_level = _STOP_MULT * d_in

    for i in range(n):
        thr = shock_thresh[i]
        s_i = s[i]
        d_i = d[i]

        if position == 0:
            valid = (
                not np.isnan(thr)
                and not np.isnan(s_i)
                and not np.isnan(d_i)
                and session_ok[i] == 1.0
                and abs(s_i) > thr
            )
            if valid and d_i > d_in:
                entries_largo[i] = True
                position = 1
                entry_d = d_i
                bars_held = 0
                fav_cum = 0.0
            elif valid and d_i < -d_in:
                entries_corto[i] = True
                position = -1
                entry_d = d_i
                bars_held = 0
                fav_cum = 0.0
        else:
            ret_i = spread_ret[i]
            if np.isnan(ret_i):
                ret_i = 0.0
            bars_held += 1

            if position == 1:
                fav_cum += ret_i
            else:
                fav_cum += -ret_i

            target = conv_frac * abs(entry_d)

            do_exit = False
            if fav_cum >= target:
                do_exit = True
            elif fav_cum <= -stop_level:
                do_exit = True
            elif bars_held >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_largo[i] = True
                else:
                    exits_corto[i] = True
                position = 0
                entry_d = 0.0
                bars_held = 0
                fav_cum = 0.0

    entradas_largo = pd.Series(entries_largo, index=idx)
    salidas_largo = pd.Series(exits_largo, index=idx)
    entradas_corto = pd.Series(entries_corto, index=idx)
    salidas_corto = pd.Series(exits_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto