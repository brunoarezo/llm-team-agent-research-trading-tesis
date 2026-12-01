import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (80, 400, "int"),
    "caida_n": (3, 15, "int"),
    "vol_n": (20, 80, "int"),
    "k_caida": (1.5, 4.0, "float"),
    "recup_n": (5, 30, "int"),
}

_STOP_K = 2.5
_HOLD_MAX = 48
_ATR_N = 24


def indicators(df, trend_n, caida_n, vol_n, k_caida, recup_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    ret_caida = close.pct_change(caida_n)

    ret_1 = close.pct_change(1)
    vol_ret = ret_1.rolling(vol_n, min_periods=vol_n).std()

    umbral_caida = -k_caida * vol_ret

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    sma_recup = close.rolling(recup_n, min_periods=recup_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["ret_caida"] = ret_caida
    out["vol_ret"] = vol_ret
    out["umbral_caida"] = umbral_caida
    out["pos_en_rango"] = pos_en_rango
    out["sma_recup"] = sma_recup
    out["atr"] = atr
    out["en_tendencia_alcista"] = close > sma_trend
    return out


def generate_signals(df, trend_n, caida_n, vol_n, k_caida, recup_n):
    close = df["close"]
    ind = indicators(df, trend_n, caida_n, vol_n, k_caida, recup_n)

    tendencia_ok = ind["en_tendencia_alcista"].fillna(False)
    caida_fuerte = ind["ret_caida"] < ind["umbral_caida"]
    cierre_bajo = ind["pos_en_rango"] <= (1.0 / 3.0)

    señal_entrada = tendencia_ok & caida_fuerte & cierre_bajo.fillna(False)
    señal_entrada = señal_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_recup = ind["sma_recup"].values
    atr = ind["atr"].values
    close_vals = close.values
    entrada_vals = señal_entrada.values

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    stop_precio = np.nan

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                atr_i = atr[i]
                if np.isnan(atr_i):
                    continue
                en_posicion = True
                barras_en_posicion = 0
                precio_entrada = close_vals[i]
                stop_precio = precio_entrada - _STOP_K * atr_i
                entries.iloc[i] = True
        else:
            barras_en_posicion += 1
            precio_actual = close_vals[i]
            recup_i = sma_recup[i]

            salir = False
            if not np.isnan(recup_i) and precio_actual >= recup_i:
                salir = True
            elif barras_en_posicion >= _HOLD_MAX:
                salir = True
            elif precio_actual <= stop_precio:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                stop_precio = np.nan

    return entries, exits