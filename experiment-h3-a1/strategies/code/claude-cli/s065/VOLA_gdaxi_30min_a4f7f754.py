import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "q_bajo": (0.2, 0.6, "float"),
    "ret_n": (2, 12, "int"),
    "hold_bars": (2, 8, "int"),
    "tp_pct": (0.3, 3.0, "float"),
}


def indicators(df, vol_n, q_bajo, ret_n, hold_bars, tp_pct):
    idx = df.index
    time_key = idx.hour * 60 + idx.minute

    vol = df["volume"].astype(float)
    v_rel = pd.Series(np.nan, index=idx, dtype=float)

    df_tmp = pd.DataFrame({"volume": vol, "time_key": time_key}, index=idx)

    for tk, group in df_tmp.groupby("time_key"):
        g_vol = group["volume"]
        avg_prev = g_vol.shift(1).rolling(window=vol_n, min_periods=vol_n).mean()
        ratio = g_vol / avg_prev
        v_rel.loc[group.index] = ratio.values

    ret_acum = df["close"].pct_change(periods=ret_n)

    out = pd.DataFrame(index=idx)
    out["v_rel"] = v_rel
    out["ret_acum"] = ret_acum
    out["time_key"] = time_key
    return out


def generate_signals(df, vol_n, q_bajo, ret_n, hold_bars, tp_pct):
    ind = indicators(df, vol_n, q_bajo, ret_n, hold_bars, tp_pct)
    idx = df.index

    v_rel = ind["v_rel"]
    ret_acum = ind["ret_acum"]

    hora_ini = 9
    ventana_h = 1.5
    hour_frac = idx.hour + idx.minute / 60.0
    en_franja = (hour_frac >= hora_ini) & (hour_frac < hora_ini + ventana_h)

    q_bajo_val = v_rel.quantile(q_bajo)

    cond_vol_bajo = v_rel < q_bajo_val
    cond_no_bajista = ret_acum >= 0

    raw_signal = en_franja & cond_vol_bajo & cond_no_bajista
    raw_signal = raw_signal.fillna(False)

    entries = raw_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    close = df["close"].astype(float).values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    tp_frac = tp_pct / 100.0
    sl_frac = tp_pct / 100.0  # placeholder, overwritten below via param sl not present

    in_pos = False
    entry_i = -1
    entry_price = np.nan

    for i in range(n):
        if in_pos:
            ret_desde_entrada = (close[i] / entry_price) - 1.0
            bars_since = i - entry_i
            if bars_since >= hold_bars or ret_desde_entrada >= tp_frac or ret_desde_entrada <= -tp_frac:
                exits_arr[i] = True
                in_pos = False
                entry_i = -1
                entry_price = np.nan

        if not in_pos and entries_arr[i]:
            in_pos = True
            entry_i = i
            entry_price = close[i]

    if in_pos and n > 0:
        exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=idx)
    entries = pd.Series(entries_arr, index=idx)

    return entries, exits