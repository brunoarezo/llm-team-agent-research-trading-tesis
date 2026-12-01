import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_act": (0.3, 1.0, "float"),
    "vent_ref": (20, 100, "int"),
    "max_caida": (0.5, 3.0, "float"),
    "vent_tend": (20, 150, "int"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, umbral_act, vent_ref, max_caida, vent_tend, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    idx = df.index

    weekday = idx.weekday
    hour = idx.hour

    es_finde = (weekday == 5) | (weekday == 6)
    es_nocturna = (weekday < 5) & ((hour >= 22) | (hour < 6))
    ventana_baja_actividad = es_finde | es_nocturna

    vol_mediana = volume.rolling(vent_ref, min_periods=vent_ref).median().shift(1)
    vol_ratio = volume / vol_mediana

    ret_barra = (close - open_) / open_

    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(vent_ref, min_periods=vent_ref).mean().shift(1)

    caida_abs = (close - open_).abs()
    caida_en_atr = caida_abs / atr

    media_tend = close.rolling(vent_tend, min_periods=vent_tend).mean()

    out = pd.DataFrame(index=idx)
    out["ventana_baja_actividad"] = ventana_baja_actividad.astype(float)
    out["vol_ratio"] = vol_ratio
    out["ret_barra"] = ret_barra
    out["atr"] = atr
    out["caida_en_atr"] = caida_en_atr
    out["media_tend"] = media_tend
    out["close"] = close
    out["high"] = high

    return out


def generate_signals(df, umbral_act, vent_ref, max_caida, vent_tend, hold_bars):
    ind = indicators(df, umbral_act, vent_ref, max_caida, vent_tend, hold_bars)

    close = df["close"]

    cond_ventana = ind["ventana_baja_actividad"] > 0.5
    cond_vaciado = ind["vol_ratio"] < umbral_act
    cond_ret_neg = ind["ret_barra"] < 0
    cond_caida_limitada = ind["caida_en_atr"] <= max_caida
    cond_sobre_tendencia = close > ind["media_tend"]

    senal = (
        cond_ventana
        & cond_vaciado
        & cond_ret_neg
        & cond_caida_limitada
        & cond_sobre_tendencia
    )

    senal = senal.fillna(False)

    entries = senal.copy()
    exits = pd.Series(False, index=df.index)

    n = len(df)
    senal_arr = senal.to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    stop_atr = 2.5

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    signal_high = np.nan

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_pos:
            if senal_arr[i]:
                entries_arr[i] = True
        else:
            bars_since = i - entry_idx
            precio_actual = close_arr[i]
            atr_ref = atr_arr[entry_idx]

            salida_tiempo = bars_since >= hold_bars
            salida_recupero = precio_actual >= signal_high
            salida_stop = (
                not np.isnan(atr_ref)
                and (entry_price - precio_actual) >= stop_atr * atr_ref
            )

            if salida_tiempo or salida_recupero or salida_stop:
                exits_arr[i] = True
                in_pos = False

        if entries_arr[i] and not in_pos:
            in_pos = True
            entry_idx = i
            entry_price = close_arr[i]
            signal_high = high_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits