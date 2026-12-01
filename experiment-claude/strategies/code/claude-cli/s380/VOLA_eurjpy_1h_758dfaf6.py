import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.3, 3.5, "float"),
    "n_atr": (5, 30, "int"),
    "tercio_cierre": (0.15, 0.45, "float"),
    "hold_max": (3, 20, "int"),
    "stop_mult": (0.3, 2.0, "float"),
}


def indicators(df, k_rango, n_atr, tercio_cierre, hold_max, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_media = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    rango_barra = high - low

    ratio_rango = rango_barra / atr_media.replace(0, np.nan)

    denom = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    retorno_barra = close - df["open"]

    sma_ctx = close.rolling(window=n_atr, min_periods=n_atr).mean()
    min_2n = low.rolling(window=2 * n_atr, min_periods=2 * n_atr).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_media"] = atr_media
    out["rango_barra"] = rango_barra
    out["ratio_rango"] = ratio_rango
    out["posicion_cierre"] = posicion_cierre
    out["retorno_barra"] = retorno_barra
    out["sma_ctx"] = sma_ctx
    out["min_2n_prev"] = min_2n
    out["k_rango_umbral"] = k_rango
    out["tercio_umbral"] = tercio_cierre

    return out


def generate_signals(df, k_rango, n_atr, tercio_cierre, hold_max, stop_mult):
    ind = indicators(df, k_rango, n_atr, tercio_cierre, hold_max, stop_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_rango = ind["ratio_rango"] > k_rango
    cond_cierre_bajo = ind["posicion_cierre"] < tercio_cierre
    cond_retorno_neg = ind["retorno_barra"] < 0
    cond_bajo_media = close < ind["sma_ctx"]
    cond_sobre_min = close > ind["min_2n_prev"]

    senal_barra = (
        cond_rango
        & cond_cierre_bajo
        & cond_retorno_neg
        & cond_bajo_media
        & cond_sobre_min
    ).fillna(False)

    entries = senal_barra.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    rango_medio = ind["atr_media"]

    in_position = False
    entry_idx = None
    signal_low = None
    signal_mid = None
    stop_level = None

    idx_list = df.index

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                sig_i = i - 1  # barra señal es la anterior a la entrada
                if sig_i >= 0:
                    sig_high = high.iloc[sig_i]
                    sig_low = low.iloc[sig_i]
                    signal_low = sig_low
                    signal_mid = (sig_high + sig_low) / 2.0
                    rm = rango_medio.iloc[sig_i]
                    if pd.isna(rm):
                        rm = 0.0
                    stop_level = sig_low - stop_mult * rm
                else:
                    in_position = False
        else:
            cond_a = close.iloc[i] > signal_mid if signal_mid is not None else False
            cond_b = (i - entry_idx) >= hold_max
            cond_c = (
                close.iloc[i] < stop_level if stop_level is not None else False
            )

            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                signal_low = None
                signal_mid = None
                stop_level = None

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits