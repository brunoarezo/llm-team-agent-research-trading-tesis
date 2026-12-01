import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_atr": (0.5, 2.0, "float"),
    "vol_ratio": (0.5, 1.3, "float"),
    "ventana_vol": (10, 100, "int"),
    "sma_filtro": (50, 300, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, caida_atr, vol_ratio, ventana_vol, sma_filtro, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    ret = close.pct_change()
    dislocacion_thresh = -caida_atr * (atr / close)

    vol_media = volume.shift(1).rolling(window=ventana_vol, min_periods=ventana_vol).mean()
    vol_rel = volume / vol_media

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    sma = close.rolling(window=sma_filtro, min_periods=sma_filtro).mean()

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret"] = ret
    out["dislocacion_thresh"] = dislocacion_thresh
    out["vol_rel"] = vol_rel
    out["pos_en_rango"] = pos_en_rango
    out["sma"] = sma
    out["midpoint"] = midpoint
    out["close"] = close
    out["low"] = low
    out["high"] = high
    return out


def generate_signals(df, caida_atr, vol_ratio, ventana_vol, sma_filtro, hold_max):
    ind = indicators(df, caida_atr, vol_ratio, ventana_vol, sma_filtro, hold_max)

    close = df["close"]
    low = df["low"]
    atr = ind["atr"]

    cond_dislocacion = ind["ret"] < ind["dislocacion_thresh"]
    cond_baja_actividad = ind["vol_rel"] < vol_ratio
    cond_tercio_inferior = ind["pos_en_rango"] < (1.0 / 3.0)
    cond_tendencia = close > ind["sma"]

    valid = (
        ind["ret"].notna()
        & ind["vol_rel"].notna()
        & ind["pos_en_rango"].notna()
        & ind["sma"].notna()
    )

    entry_signal = (
        cond_dislocacion
        & cond_baja_actividad
        & cond_tercio_inferior
        & cond_tendencia
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_idx = -1

    entry_signal_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    midpoint_arr = ind["midpoint"].to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_idx = i
        else:
            bars_in_pos += 1
            close_i = close_arr[i]
            midpoint_entry = midpoint_arr[entry_idx]
            low_entry = low_arr[entry_idx]
            atr_entry = atr_arr[entry_idx]

            cond_recupera = (not np.isnan(midpoint_entry)) and close_i >= midpoint_entry
            cond_hold = bars_in_pos >= hold_max
            cond_stop = (
                (not np.isnan(low_entry)) and (not np.isnan(atr_entry))
                and close_i < (low_entry - 0.5 * atr_entry)
            )

            if cond_recupera or cond_hold or cond_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_idx = -1

    return entries, exits