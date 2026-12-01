import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hour_shift": (2, 10, "int"),
    "lookback": (10, 60, "int"),
    "drop_k": (0.5, 3.0, "float"),
    "stop_k": (1.0, 5.0, "float"),
    "trend_len": (20, 200, "int"),
}


def indicators(df, hour_shift, lookback, drop_k, stop_k, trend_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour_shift = int(hour_shift)
    lookback = int(lookback)
    trend_len = int(trend_len)

    # Retorno nocturno: desde el close de hace hour_shift barras hasta el close previo
    # (barra de referencia = close[t-1], barra "de apertura de sesion" = close[t-1-hour_shift])
    close_prev = close.shift(1)
    close_ref = close.shift(1 + hour_shift)
    ret_noche = np.log(close_prev / close_ref)

    # Volatilidad de referencia: rango relativo medio de las 'lookback' barras
    # anteriores al inicio de la ventana ilíquida (shift adicional de hour_shift+1)
    rango_rel = (high - low) / close
    atr_ref = rango_rel.shift(1 + hour_shift).rolling(lookback).mean()

    # Media móvil de tendencia (con datos hasta la barra anterior)
    trend_ma = close.shift(1).rolling(trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_noche"] = ret_noche
    out["atr_ref"] = atr_ref
    out["trend_ma"] = trend_ma
    out["close_ref"] = close_ref
    out["umbral_caida"] = -drop_k * atr_ref
    return out


def generate_signals(df, hour_shift, lookback, drop_k, stop_k, trend_len):
    close = df["close"]
    ind = indicators(df, hour_shift, lookback, drop_k, stop_k, trend_len)

    ret_noche = ind["ret_noche"]
    atr_ref = ind["atr_ref"]
    trend_ma = ind["trend_ma"]
    close_ref = ind["close_ref"]

    close_prev = close.shift(1)

    cond_caida = ret_noche < (-drop_k * atr_ref)
    cond_tendencia = close_prev > trend_ma
    cond_validos = atr_ref.notna() & trend_ma.notna() & ret_noche.notna()

    entries = cond_caida & cond_tendencia & cond_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    close_ref_vals = close_ref.to_numpy()
    atr_ref_vals = atr_ref.to_numpy()

    hold_max = int(round(lookback / 2)) if lookback >= 2 else 1
    hold_max = max(hold_max, 1)

    in_position = False
    exit_target_idx = -1

    positions_end = np.full(n, -1, dtype=np.int64)

    for i in entry_idx:
        if i + 1 >= n:
            continue
        entry_pos = i + 1
        entry_price = close_vals[entry_pos]
        ref_price = close_ref_vals[i]
        atr = atr_ref_vals[i]
        if np.isnan(ref_price) or np.isnan(atr):
            continue
        stop_price = entry_price - stop_k * atr * entry_price if False else entry_price * (1 - stop_k * atr)

        exit_pos = None
        limit = min(entry_pos + hold_max, n - 1)
        for j in range(entry_pos, limit + 1):
            price_j = close_vals[j]
            if price_j <= stop_price:
                exit_pos = j
                break
            if price_j >= ref_price:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit

        exits.iloc[exit_pos] = True

    return entries, exits