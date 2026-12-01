import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 10, "int"),          # barras del retorno acumulado de la caida forzada
    "m": (1.0, 4.0, "float"),     # multiplo de desviaciones tipicas para considerar "caida forzada"
    "N": (10, 60, "int"),         # ventana para la std de retornos de k barras y para la media de volumen
    "v": (1.5, 5.0, "float"),     # multiplo sobre la media de volumen para considerar "pico de actividad"
    "M": (50, 300, "int"),        # ventana de la media simple que define la tendencia estructural
}

# Parametro fijo (no es libre: no entra en PARAM_SPACE ni se optimiza).
# Limite de barras en posicion antes de forzar la salida por tiempo.
_HOLD_MAX_BARS = 72


def indicators(df, k, m, N, v, M):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas k barras (causal: usa close actual y close de hace k barras).
    ret_k = close.pct_change(k)

    # Desviacion tipica de esos retornos de k barras, medida sobre una ventana movil de N barras.
    std_ret_k = ret_k.rolling(N).std()

    # Volumen de tics vs su media movil de N barras.
    vol_ma = volume.rolling(N).mean()
    vol_ratio = volume / vol_ma

    # Filtro estructural: media simple de M barras y su pendiente.
    sma_M = close.rolling(M).mean()
    sma_slope = sma_M.diff()

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["std_ret_k"] = std_ret_k
    out["drop_threshold"] = -m * std_ret_k
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["sma_M"] = sma_M
    out["sma_slope"] = sma_slope
    out["trend_ok"] = (close > sma_M) | (sma_slope >= 0)
    out["capitulation"] = (ret_k < out["drop_threshold"]) & (vol_ratio > v)
    out["raw_entry"] = out["capitulation"] & out["trend_ok"]
    return out


def generate_signals(df, k, m, N, v, M):
    close = df["close"].values
    low = df["low"].values
    n = len(df)

    ind = indicators(df, k, m, N, v, M)
    raw_entry = ind["raw_entry"].fillna(False).values
    vol_ratio = ind["vol_ratio"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    cap_low = np.nan
    pre_drop_close = np.nan

    min_warmup = max(k, N, M) + 1

    for t in range(n):
        if t < min_warmup:
            continue

        if not in_position:
            if raw_entry[t]:
                entries[t] = True
                in_position = True
                entry_price = close[t]
                entry_idx = t
                cap_low = low[t]
                prev_idx = t - k
                pre_drop_close = close[prev_idx] if prev_idx >= 0 else np.nan
        else:
            vr = vol_ratio[t]
            c = close[t]

            cond_normalization = (not np.isnan(vr)) and (vr < 1.0) and (c > entry_price)
            cond_recover = (not np.isnan(pre_drop_close)) and (c > pre_drop_close)
            cond_time = (t - entry_idx) >= _HOLD_MAX_BARS
            cond_stop = c < cap_low

            if cond_normalization or cond_recover or cond_time or cond_stop:
                exits[t] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                cap_low = np.nan
                pre_drop_close = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits