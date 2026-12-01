import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_caida": (0.5, 3.0, "float"),
    "k_vol": (1.2, 4.0, "float"),
    "ma_larga": (50, 300, "int"),
    "k_stop": (0.5, 3.0, "float"),
}

HORA_INI = 9
HORA_FIN = 16
VOL_LB = 20
HOLD_BARS = 6


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _vol_ratio(df, vol_lb):
    hour = df.index.hour
    vol = df["volume"]
    n = len(df)
    med = np.full(n, np.nan)
    # Para cada hora del día, calculamos la mediana de las últimas vol_lb
    # observaciones de esa misma hora, usando solo datos ya pasados.
    for h in np.unique(hour):
        idx = np.where(hour == h)[0]
        vals = vol.values[idx]
        med_h = np.empty(len(idx))
        med_h[:] = np.nan
        for i in range(len(idx)):
            lo = max(0, i - vol_lb)
            if i == 0:
                med_h[i] = np.nan
            else:
                med_h[i] = np.median(vals[lo:i])
        med[idx] = med_h
    med_series = pd.Series(med, index=df.index)
    ratio = vol / med_series.replace(0, np.nan)
    return ratio


def indicators(df, atr_n, k_caida, k_vol, ma_larga, k_stop):
    atr = _atr(df, atr_n)
    desplazamiento = (df["close"] - df["open"]) / atr.replace(0, np.nan)
    vol_ratio = _vol_ratio(df, VOL_LB)
    ma_secular = df["close"].shift(1).rolling(ma_larga, min_periods=ma_larga).mean()
    hora = pd.Series(df.index.hour, index=df.index)
    en_horario = (hora >= HORA_INI) & (hora <= HORA_FIN)

    max_prev_atr_n = df["high"].shift(1).rolling(atr_n, min_periods=atr_n).max()
    min_prev_atr_n = df["low"].shift(1).rolling(atr_n, min_periods=atr_n).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "desplazamiento_atr": desplazamiento,
            "vol_ratio": vol_ratio,
            "ma_secular": ma_secular,
            "en_horario": en_horario.astype(float),
            "max_prev_atr_n": max_prev_atr_n,
            "min_prev_atr_n": min_prev_atr_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_caida, k_vol, ma_larga, k_stop):
    ind = indicators(df, atr_n, k_caida, k_vol, ma_larga, k_stop)

    caida_significativa = ind["desplazamiento_atr"] < -k_caida
    volumen_disparado = ind["vol_ratio"] > k_vol
    tendencia_alcista = df["close"] > ind["ma_secular"]
    en_horario = ind["en_horario"] > 0.5

    entries = (
        caida_significativa
        & volumen_disparado
        & tendencia_alcista
        & en_horario
    ).fillna(False)

    entries = entries.to_numpy()
    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    max_prev_atr_n = ind["max_prev_atr_n"].to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    umbral_recuperacion = np.nan
    umbral_stop = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            salida_por_tiempo = bars_since_entry >= HOLD_BARS
            salida_por_recuperacion = (
                not np.isnan(umbral_recuperacion) and close[i] > umbral_recuperacion
            )
            salida_por_stop = (
                not np.isnan(umbral_stop) and close[i] < umbral_stop
            )
            if salida_por_tiempo or salida_por_recuperacion or salida_por_stop:
                exits[i] = True
                in_position = False
                entry_idx = -1
                umbral_recuperacion = np.nan
                umbral_stop = np.nan

        if (not in_position) and entries[i]:
            in_position = True
            entry_idx = i
            entry_low = low[i]
            entry_atr = atr_arr[i]
            umbral_recuperacion = max_prev_atr_n[i]
            if not np.isnan(entry_atr):
                umbral_stop = entry_low - k_stop * entry_atr
            else:
                umbral_stop = np.nan

    entries_out = pd.Series(entries, index=df.index)
    exits_out = pd.Series(exits, index=df.index)
    return entries_out, exits_out