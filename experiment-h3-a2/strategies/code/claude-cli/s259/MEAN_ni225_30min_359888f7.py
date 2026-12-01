import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (5, 40, "int"),      # m: ventana para la media de volumen previo
    "dec_mult": (0.3, 1.2, "float"),   # umbral: volumen actual < media * dec_mult
    "caida_min": (0.3, 3.0, "float"),  # caída mínima acumulada en múltiplos de ATR
    "hold_max": (2, 16, "int"),        # barras máximas en posición
    "max_entry_bar": (2, 16, "int"),   # nº máx. de barras desde la apertura de sesión permitidas para entrar
}

# Constantes de mercado (no son parámetros libres porque no describen una
# tesis a calibrar, sino un hecho de calendario: el horario aproximado de
# cierre de la sesión de Tokio, en la zona horaria del índice de datos).
_ATR_N = 14
_SESSION_CLOSE_HOUR = 15


def indicators(df, vol_window, dec_mult, caida_min, hold_max, max_entry_bar):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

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

    # Media de volumen calculada SOLO con barras pasadas (shift(1) antes del
    # rolling), para que el volumen actual no contamine su propia referencia.
    vol_ma = volume.shift(1).rolling(vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / vol_ma

    # Caída acumulada de las tres últimas barras (positiva si hay descenso).
    drop3 = close.shift(3) - close
    drop3_atr = drop3 / atr

    desc_run = (
        (close < close.shift(1))
        & (close.shift(1) < close.shift(2))
        & (close.shift(2) < close.shift(3))
    ).astype(float)

    # Barras transcurridas desde la apertura de la sesión de cada día,
    # contadas solo con información ya observada (cumcount no mira al
    # futuro: para la barra t solo cuenta las barras 0..t del mismo día).
    day = df.index.normalize()
    bars_since_open = df.groupby(day).cumcount().astype(float)
    bars_since_open.index = df.index

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    out["drop3"] = drop3
    out["drop3_atr"] = drop3_atr
    out["desc_run"] = desc_run
    out["bars_since_open"] = bars_since_open
    return out


def generate_signals(df, vol_window, dec_mult, caida_min, hold_max, max_entry_bar):
    ind = indicators(df, vol_window, dec_mult, caida_min, hold_max, max_entry_bar)

    close = df["close"]
    volume = df["volume"]

    desc_run = ind["desc_run"] > 0.5
    vol_decreasing = (volume < ind["vol_ma"] * dec_mult) & ind["vol_ma"].notna()
    drop_ok = (ind["drop3"] >= caida_min * ind["atr"]) & ind["atr"].notna()
    early_session = ind["bars_since_open"] <= float(max_entry_bar)

    raw_entries = desc_run & vol_decreasing & drop_ok & early_session

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    raw_vals = raw_entries.values
    day_vals = df.index.normalize().values
    hours = np.array([ts.hour for ts in df.index])

    in_position = False
    entry_bar_idx = -1
    close_ref = np.nan

    for i in range(n):
        if in_position:
            held = i - entry_bar_idx
            new_day = day_vals[i] != day_vals[entry_bar_idx]
            recovered = close_vals[i] > close_ref
            force_close = hours[i] >= _SESSION_CLOSE_HOUR

            if recovered or held >= hold_max or new_day or force_close:
                exits.iloc[i] = True
                in_position = False
            continue

        if i >= 1 and raw_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_bar_idx = i
            close_ref = close_vals[i - 1]

    return entries, exits