import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 150, "int"),
    "n_caida": (2, 6, "int"),
    "caida_atr": (0.8, 3.0, "float"),
    "pct_actividad": (0.6, 0.95, "float"),
    "hold_max": (5, 40, "int"),
}

_ATR_N = 14
_VENT_ACTIVIDAD = 60
_MAX_CAIDA_ATR = 6.0


def indicators(df, ma_largo, n_caida, caida_atr, pct_actividad, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ma = close.rolling(ma_largo).mean()
    ma_prev = ma.shift(ma_largo)

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(_ATR_N).mean()

    ret_n = close - close.shift(n_caida)
    caida_norm = -ret_n / atr.replace(0, np.nan)

    act_n = volume.rolling(n_caida).sum()
    act_pct = act_n.rolling(_VENT_ACTIVIDAD).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    max_prev = high.shift(1).rolling(n_caida + 2).max()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_prev"] = ma_prev
    out["atr"] = atr
    out["caida_norm"] = caida_norm
    out["act_n"] = act_n
    out["act_pct"] = act_pct
    out["max_prev"] = max_prev
    return out


def generate_signals(df, ma_largo, n_caida, caida_atr, pct_actividad, hold_max):
    ind = indicators(df, ma_largo, n_caida, caida_atr, pct_actividad, hold_max)
    close = df["close"]

    regimen_alcista = (close > ind["ma"]) & (ind["ma"] > ind["ma_prev"])
    venta_rapida = ind["caida_norm"] > caida_atr
    no_ruptura = ind["caida_norm"] <= _MAX_CAIDA_ATR
    venta_forzada = ind["act_pct"] > pct_actividad

    entradas = (regimen_alcista & venta_rapida & no_ruptura & venta_forzada).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entradas.to_numpy())

    close_vals = close.to_numpy()
    ma_vals = ind["ma"].to_numpy()
    max_prev_vals = ind["max_prev"].to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        entry_bar = i + 1
        if entry_bar >= n:
            continue
        if entry_bar <= last_exit_covered:
            continue
        target_max = max_prev_vals[i]
        exit_bar = None
        limit = min(n - 1, entry_bar + hold_max)
        for j in range(entry_bar, n):
            if j > entry_bar and not np.isnan(target_max) and close_vals[j] > target_max:
                exit_bar = j
                break
            if not np.isnan(ma_vals[j]) and close_vals[j] < ma_vals[j]:
                exit_bar = j
                break
            if j >= limit:
                exit_bar = j
                break
        if exit_bar is not None:
            exits.iloc[exit_bar] = True
            last_exit_covered = exit_bar

    return entradas, exits