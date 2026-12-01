import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "max_hold": (10, 100, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, max_hold):
    close_a, close_b = df_a["close"].align(df_b["close"], join="inner")

    # x = log(xbrusd) - log(xtiusd): spread de calidad Brent-WTI
    x = np.log(close_a) - np.log(close_b)

    sma = x.rolling(window=lookback, min_periods=lookback).mean()
    std = x.rolling(window=lookback, min_periods=lookback).std()
    z = (x - sma) / std

    # Percentil 20 histórico de la volatilidad del spread, calculado solo
    # con información hasta la barra actual (expanding, sin mirar al futuro).
    vol_threshold = std.expanding(min_periods=lookback).quantile(0.20)
    vol_ok = (std > vol_threshold).astype(float)

    out = pd.DataFrame(index=x.index)
    out["x"] = x
    out["sma"] = sma
    out["std"] = std
    out["z"] = z
    out["vol_threshold"] = vol_threshold
    out["vol_ok"] = vol_ok
    out["entry_upper"] = entry_z
    out["entry_lower"] = -entry_z
    out["exit_band"] = exit_z
    out["stop_band"] = stop_z
    out["max_hold_bars"] = float(max_hold)
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, stop_z, max_hold):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, max_hold)
    idx = ind.index
    z_vals = ind["z"].values
    vol_ok_vals = ind["vol_ok"].values
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo A/corto B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        vi_raw = vol_ok_vals[i]
        vi = bool(vi_raw) if not np.isnan(vi_raw) else False

        exited_this_bar = False

        if position == 1:
            bars_in_pos += 1
            if abs(zi) <= exit_z or abs(zi) >= stop_z or bars_in_pos >= max_hold:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= exit_z or abs(zi) >= stop_z or bars_in_pos >= max_hold:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True

        # No se abre una posición nueva en la misma barra en que se cierra otra:
        # solo se evalúa entrada cuando ya se llegaba plano a esta barra.
        if position == 0 and not exited_this_bar:
            if vi and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto