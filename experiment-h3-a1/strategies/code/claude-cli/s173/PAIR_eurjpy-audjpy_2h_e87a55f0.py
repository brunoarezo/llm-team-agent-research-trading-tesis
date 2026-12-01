import numpy as np
import pandas as pd

PARAM_SPACE = {
    "win": (10, 100, "int"),        # ventana para media/desviacion/z-score del spread
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada en desviaciones estandar
    "z_out": (0.0, 1.5, "float"),   # umbral de reversion para cerrar
    "vol_pct": (50.0, 95.0, "float"),  # percentil de volatilidad realizada que no debe superarse para entrar
    "hold_max": (10, 150, "int"),   # barras maximas en posicion
}


def _spread_indicators(df_a, df_b, win, z_in, z_out, vol_pct, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=win, min_periods=win).mean()
    spread_std = spread.rolling(window=win, min_periods=win).std()
    zscore = (spread - spread_mean) / spread_std

    # volatilidad realizada del spread (desviacion de sus variaciones barra a barra)
    spread_diff = spread.diff()
    realized_vol = spread_diff.rolling(window=win, min_periods=win).std()

    # percentil causal de esa volatilidad: solo mira historia pasada (rolling, no centrado)
    vol_lookback = max(win * 3, win + 5)
    vol_threshold = realized_vol.rolling(window=vol_lookback, min_periods=win).quantile(vol_pct / 100.0)
    vol_ok = realized_vol < vol_threshold

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["vol_ok"] = vol_ok
    return out


def indicators(df_a, df_b, win, z_in, z_out, vol_pct, hold_max):
    return _spread_indicators(df_a, df_b, win, z_in, z_out, vol_pct, hold_max)


def generate_signals(df_a, df_b, win, z_in, z_out, vol_pct, hold_max):
    ind = _spread_indicators(df_a, df_b, win, z_in, z_out, vol_pct, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zscore = ind["zscore"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy()

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        z = zscore[i]
        if np.isnan(z):
            continue
        ok = bool(vol_ok[i])

        if state == 0:
            if ok and z < -z_in:
                entradas_largo.iloc[i] = True
                state = 1
                bars_held = 0
            elif ok and z > z_in:
                entradas_corto.iloc[i] = True
                state = -1
                bars_held = 0
        elif state == 1:
            bars_held += 1
            if abs(z) < z_out or bars_held >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            if abs(z) < z_out or bars_held >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_held = 0

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False).astype(bool)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False).astype(bool)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False).astype(bool)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto