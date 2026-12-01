import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_rango": (10, 60, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "cierre_bajo": (0.15, 0.45, "float"),
    "ma_larga": (50, 300, "int"),
    "vol_max": (0.9, 1.6, "float"),
}

_ATR_VENT = 14
_TP_MULT = 2.0
_SL_MULT = 1.5
_HOLD_MAX = 20
_EPS = 1e-9


def _atr(df, vent):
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
    return tr.rolling(vent, min_periods=vent).mean()


def indicators(df, vent_rango, k_rango, cierre_bajo, ma_larga, vol_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    mediana_rango = rango.rolling(vent_rango, min_periods=vent_rango).median()
    rango_ratio = rango / (mediana_rango + _EPS)

    pos_cierre = (close - low) / (rango + _EPS)

    retorno_barra = close - open_

    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()
    tendencia_intacta = close - sma_larga

    atr = _atr(df, _ATR_VENT)
    sma_atr = atr.rolling(20 * _ATR_VENT, min_periods=20 * _ATR_VENT).mean()
    vol_ratio = atr / (sma_atr + _EPS)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["rango_ratio"] = rango_ratio
    out["pos_cierre"] = pos_cierre
    out["retorno_barra"] = retorno_barra
    out["sma_larga"] = sma_larga
    out["tendencia_intacta"] = tendencia_intacta
    out["atr"] = atr
    out["sma_atr"] = sma_atr
    out["vol_ratio"] = vol_ratio
    out["k_rango_umbral"] = k_rango
    out["cierre_bajo_umbral"] = cierre_bajo
    out["vol_max_umbral"] = vol_max
    return out


def generate_signals(df, vent_rango, k_rango, cierre_bajo, ma_larga, vol_max):
    ind = indicators(df, vent_rango, k_rango, cierre_bajo, ma_larga, vol_max)
    close = df["close"]
    open_ = df["open"]

    cond_rango = ind["rango_ratio"] > k_rango
    cond_cierre_bajo = ind["pos_cierre"] < cierre_bajo
    cond_vela_negativa = close < open_
    cond_tendencia = ind["tendencia_intacta"] > 0
    cond_vol_normal = ind["vol_ratio"] < vol_max

    señal_barra = (
        cond_rango
        & cond_cierre_bajo
        & cond_vela_negativa
        & cond_tendencia
        & cond_vol_normal
    )

    entries = señal_barra.shift(1, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            atr_ref = entry_atr if not np.isnan(entry_atr) else 0.0
            tp_nivel = entry_close + _TP_MULT * atr_ref
            sl_nivel = entry_close - _SL_MULT * atr_ref
            salida = False
            if close_arr[i] > tp_nivel:
                salida = True
            elif close_arr[i] < sl_nivel:
                salida = True
            elif bars_in_pos >= _HOLD_MAX:
                salida = True

            if salida:
                exits_arr[i] = True
                in_pos = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_pos = True
                entry_close = close_arr[i]
                entry_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits