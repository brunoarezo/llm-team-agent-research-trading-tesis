import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_rapida": (5, 40, "int"),
    "ma_lenta": (40, 250, "int"),
    "vol_lookback": (10, 60, "int"),
    "hold_base": (5, 60, "int"),
}


def indicators(df, ma_rapida, ma_lenta, vol_lookback, hold_base):
    close = df["close"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    # retorno acumulado de las ultimas ma_rapida barras (causal)
    ret_acum = close.pct_change(ma_rapida)

    # retornos log para volatilidad realizada
    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(vol_lookback).std()

    # mediana de la vol realizada en las ultimas 250 barras (ventana causal, no centrada)
    med_window = min(250, len(df))
    vol_mediana = vol_real.rolling(med_window, min_periods=max(vol_lookback, 20)).median()

    vol_relativa = vol_real / vol_mediana

    hold_base_arr = pd.Series(hold_base, index=df.index, dtype=float)
    v_clip = vol_relativa.clip(lower=0.5)
    horizonte = (hold_base_arr / v_clip).round()
    horizonte = horizonte.clip(lower=2)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["ret_acum"] = ret_acum
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["vol_relativa"] = vol_relativa
    out["horizonte"] = horizonte
    return out


def generate_signals(df, ma_rapida, ma_lenta, vol_lookback, hold_base):
    ind = indicators(df, ma_rapida, ma_lenta, vol_lookback, hold_base)

    close = df["close"]
    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    ret_acum = ind["ret_acum"]
    horizonte = ind["horizonte"]

    cond_tendencia = (close > sma_rapida) & (sma_rapida > sma_lenta) & (ret_acum > 0)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = cond_tendencia.to_numpy()
    sma_rapida_arr = sma_rapida.to_numpy()
    close_arr = close.to_numpy()
    horizonte_arr = horizonte.to_numpy()

    in_position = False
    entry_idx = -1
    h_actual = 0

    for i in range(n):
        if not in_position:
            # posible entrada: requiere datos validos (sin NaN) en este punto
            if (
                valid[i]
                and not np.isnan(sma_rapida_arr[i])
                and not np.isnan(horizonte_arr[i])
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                h_actual = int(horizonte_arr[i])
        else:
            bars_transcurridas = i - entry_idx
            salida_media = (not np.isnan(sma_rapida_arr[i])) and (close_arr[i] < sma_rapida_arr[i])
            salida_horizonte = bars_transcurridas >= h_actual
            if salida_media or salida_horizonte:
                exits[i] = True
                in_position = False
                entry_idx = -1
                h_actual = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits