import pandas as pd

PARAM_SPACE = {
    "ma_rapido": (5, 20, "int"),
    "ma_lento": (20, 80, "int"),
    "vol_n": (5, 30, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_rapido, ma_lento, vol_n, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    sma_rapido = close.rolling(ma_rapido).mean()
    sma_lento = close.rolling(ma_lento).mean()
    vol_avg = volume.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_rapido"] = sma_rapido
    out["sma_lento"] = sma_lento
    out["vol_avg"] = vol_avg
    out["dist_close_sma_lento"] = close - sma_lento
    out["dist_close_sma_rapido"] = close - sma_rapido
    out["dist_vol_vol_avg"] = volume - vol_avg
    out["cuerpo_vela"] = close - open_
    out["tendencia_alcista"] = (close > sma_lento).astype(float)
    out["retroceso"] = ((close < sma_rapido) & (close > sma_lento)).astype(float)
    out["volumen_decreciente"] = (volume < vol_avg).astype(float)
    out["vela_alcista"] = (close > open_).astype(float)
    return out


def generate_signals(df, ma_rapido, ma_lento, vol_n, hold_max):
    ind = indicators(df, ma_rapido, ma_lento, vol_n, hold_max)

    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    tendencia_alcista = close > ind["sma_lento"]
    retroceso = (close < ind["sma_rapido"]) & (close > ind["sma_lento"])
    volumen_decreciente = volume < ind["vol_avg"]
    vela_alcista = close > open_

    entries_raw = (tendencia_alcista & retroceso & volumen_decreciente & vela_alcista).fillna(False)

    exit_cruce_sma_rapido = close > ind["sma_rapido"]
    exit_rotura_tendencia = close < ind["sma_lento"]
    exit_condicion_raw = (exit_cruce_sma_rapido | exit_rotura_tendencia).fillna(False)

    n = len(df)
    entries_vals = entries_raw.to_numpy()
    exit_vals = exit_condicion_raw.to_numpy()

    entries_out = [False] * n
    exits_out = [False] * n

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits