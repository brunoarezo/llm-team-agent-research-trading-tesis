import pandas as pd
import numpy as np
import math

# Ventana fija (no es parámetro libre) para volatilidad realizada y ATR.
VOL_LEN = 20

PARAM_SPACE = {
    "ma_larga": (100, 900, "int"),
    "ma_corta": (8, 60, "int"),
    "vol_q": (0.3, 0.8, "float"),
    "salida_atr": (0.25, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, ma_larga, ma_corta, vol_q, salida_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()
    sma_corta = close.rolling(ma_corta, min_periods=ma_corta).mean()

    # Volatilidad realizada como proxy de backwardation (inventario bajo -> vol contenida).
    ret = close.pct_change()
    realized_vol = ret.rolling(VOL_LEN, min_periods=VOL_LEN).std()

    # Cuantil histórico expandido, solo con información hasta la barra actual (sin futuro).
    vol_quantile = realized_vol.expanding(min_periods=VOL_LEN * 2).quantile(vol_q)

    # Interruptor de régimen de carry positivo.
    regime_active = (close > sma_larga) & (realized_vol < vol_quantile)

    # ATR para el objetivo de salida por toma de roll.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(VOL_LEN, min_periods=VOL_LEN).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["realized_vol"] = realized_vol
    out["vol_quantile"] = vol_quantile
    out["regime_active"] = regime_active.astype(float)
    out["atr"] = atr
    out["take_profit_level"] = sma_corta + salida_atr * atr
    return out


def generate_signals(df, ma_larga, ma_corta, vol_q, salida_atr, hold_max):
    ind = indicators(df, ma_larga, ma_corta, vol_q, salida_atr, hold_max)

    close = df["close"]
    sma_larga = ind["sma_larga"]
    sma_corta = ind["sma_corta"]
    atr = ind["atr"]
    regime_active = ind["regime_active"].astype(bool)

    close_prev = close.shift(1)
    sma_corta_prev = sma_corta.shift(1)

    # Reenganche barato dentro del régimen: el cierre vuelve a superar la media corta
    # tras haber estado por debajo (retroceso dentro del tramo de carry positivo).
    cross_back_above = (close_prev < sma_corta_prev) & (close > sma_corta)
    raw_entry = regime_active & cross_back_above

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_v = close.values
    sma_larga_v = sma_larga.values
    sma_corta_v = sma_corta.values
    atr_v = atr.values
    raw_entry_v = raw_entry.values

    for i in range(n):
        if (
            pd.isna(sma_larga_v[i])
            or pd.isna(sma_corta_v[i])
            or pd.isna(atr_v[i])
        ):
            continue

        if not in_position:
            if bool(raw_entry_v[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            take_profit = close_v[i] > (sma_corta_v[i] + salida_atr * atr_v[i])
            regime_break = close_v[i] < sma_larga_v[i]
            time_stop = bars_held >= hold_max

            if take_profit or regime_break or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits