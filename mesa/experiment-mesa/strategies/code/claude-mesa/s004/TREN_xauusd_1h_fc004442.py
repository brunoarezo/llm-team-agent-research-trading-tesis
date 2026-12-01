import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_win": (150, 900, "int"),
    "fast_win": (20, 150, "int"),
    "tgt_mult": (5.0, 20.0, "float"),
    "risk_floor": (0.2, 1.2, "float"),
}


def indicators(df, trend_win, fast_win, tgt_mult, risk_floor):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(trend_win).mean().shift(1)
    sma_rapida = close.rolling(fast_win).mean().shift(1)
    rango_s = high - low
    medrango = rango_s.rolling(50).mean().shift(1)

    riesgo_bruto = close - low

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["rango_s"] = rango_s
    out["medrango"] = medrango
    out["riesgo_bruto"] = riesgo_bruto
    out["riesgo_minimo"] = risk_floor * medrango
    return out


def generate_signals(df, trend_win, fast_win, tgt_mult, risk_floor):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, trend_win, fast_win, tgt_mult, risk_floor)
    sma_lenta = ind["sma_lenta"]
    sma_rapida = ind["sma_rapida"]
    medrango = ind["medrango"]

    cond_tendencia = close > sma_lenta
    cond_perfora = low < sma_rapida
    cond_recupera = close > sma_rapida
    cond_riesgo = (close - low) >= (risk_floor * medrango)

    senal_candidata = cond_tendencia & cond_perfora & cond_recupera & cond_riesgo
    senal_candidata = senal_candidata.fillna(False).to_numpy()

    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    stop_level = 0.0
    objetivo = 0.0
    idx_entrada = -1

    for t in range(n):
        if not en_posicion:
            if senal_candidata[t]:
                entries[t] = True
                en_posicion = True
                idx_entrada = t
                stop_level = low_arr[t]
                riesgo = close_arr[t] - low_arr[t]
                objetivo = close_arr[t] + tgt_mult * riesgo
        else:
            c = close_arr[t]
            tiempo_limite = (t - idx_entrada) >= 700
            if c < stop_level or c >= objetivo or tiempo_limite:
                exits[t] = True
                en_posicion = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits