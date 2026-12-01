import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),
    "lookback": (5, 40, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "drop_thr": (0.02, 0.15, "float"),
}


def _spread_zscore(df_a, df_b, vol_window, lookback, z_window):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    vol_a = ret_a.rolling(vol_window).std()
    vol_b = ret_b.rolling(vol_window).std()

    norm_a = ret_a / vol_a
    norm_b = ret_b / vol_b

    cum_norm_a = norm_a.rolling(lookback).sum()
    cum_norm_b = norm_b.rolling(lookback).sum()

    spread = cum_norm_a - cum_norm_b

    spread_mean = spread.rolling(z_window).mean()
    spread_std = spread.rolling(z_window).std()

    zscore = (spread - spread_mean) / spread_std

    return ret_a, ret_b, spread, spread_mean, spread_std, zscore


def indicators(df_a, df_b, vol_window, lookback, z_window, z_entry, drop_thr):
    ret_a, ret_b, spread, spread_mean, spread_std, zscore = _spread_zscore(
        df_a, df_b, vol_window, lookback, z_window
    )

    drop_a_3 = df_a["close"].pct_change(3)
    drop_b_3 = df_b["close"].pct_change(3)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["drop_a_3"] = drop_a_3
    out["drop_b_3"] = drop_b_3

    return out


def generate_signals(df_a, df_b, vol_window, lookback, z_window, z_entry, drop_thr):
    ind = indicators(df_a, df_b, vol_window, lookback, z_window, z_entry, drop_thr)

    zscore = ind["zscore"]
    drop_a_3 = ind["drop_a_3"]
    drop_b_3 = ind["drop_b_3"]
    z_exit = z_entry * 0.4

    valid = zscore.notna() & drop_a_3.notna() & drop_b_3.notna()

    # Spread barato: comprar A (adausd) / vender B (solusd).
    # Esto ocurre cuando B se desploma de forma abrupta y solo (la caída
    # abrupta rezagada la explica B), empujando el spread hacia abajo.
    cheap_spread = zscore < -z_entry
    b_dropped_hard = drop_b_3 < -drop_thr
    entradas_largo = valid & cheap_spread & b_dropped_hard

    # Spread caro: vender A / comprar B. Ocurre cuando A se desploma
    # de forma abrupta.
    expensive_spread = zscore > z_entry
    a_dropped_hard = drop_a_3 < -drop_thr
    entradas_corto = valid & expensive_spread & a_dropped_hard

    # Exclusividad: si por algún motivo coincidieran (no debería, dado que
    # cheap/expensive son mutuamente excluyentes por el signo del z-score),
    # forzamos exclusión.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valid & (zscore >= -z_exit)
    salidas_corto = valid & (zscore <= z_exit)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto