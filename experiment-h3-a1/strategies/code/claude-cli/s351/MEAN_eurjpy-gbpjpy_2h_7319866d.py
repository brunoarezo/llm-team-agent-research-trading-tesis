import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (60, 120, "int"),
    "z_entry": (1.2, 2.5, "float"),
    "z_exit": (0.2, 1.2, "float"),
    "z_stop": (2.5, 4.5, "float"),
    "hold_max": (20, 90, "int"),
}

VOL_FAST = 10
VOL_SLOW = 40
VOL_RATIO = 1.2


def _compute(df_a, df_b, z_n):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    z_raw = (spread - media) / desv
    z = z_raw.shift(1)

    d_spread = spread.diff()
    vol_fast = d_spread.rolling(window=VOL_FAST, min_periods=VOL_FAST).std(ddof=0)
    vol_slow = d_spread.rolling(window=VOL_SLOW, min_periods=VOL_SLOW).std(ddof=0)
    vol_fast_shift = vol_fast.shift(1)
    vol_slow_shift = vol_slow.shift(1)

    return spread, media, desv, z, vol_fast_shift, vol_slow_shift


def indicators(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max):
    spread, media, desv, z, vol_fast, vol_slow = _compute(df_a, df_b, z_n)

    out = pd.DataFrame(index=df_a.index.copy())
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_fast"] = vol_fast
    out["vol_slow"] = vol_slow
    out["vol_ratio"] = vol_fast / vol_slow

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, z_stop, hold_max):
    spread, media, desv, z, vol_fast, vol_slow = _compute(df_a, df_b, z_n)

    n = len(z)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    vol_fast_vals = vol_fast.to_numpy()
    vol_slow_vals = vol_slow.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vf = vol_fast_vals[i]
        vs = vol_slow_vals[i]

        if np.isnan(zi) or np.isnan(vf) or np.isnan(vs) or vs == 0:
            continue

        no_expansion = vf < (VOL_RATIO * vs)

        if position == 0:
            if zi < -z_entry and no_expansion:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry and no_expansion:
                ec[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_exit or zi < -z_stop or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_exit or zi > z_stop or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=index)
    salidas_largo = pd.Series(sl, index=index)
    entradas_corto = pd.Series(ec, index=index)
    salidas_corto = pd.Series(sc, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto