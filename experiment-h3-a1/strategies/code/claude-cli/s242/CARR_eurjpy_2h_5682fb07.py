import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 11, "int"),   # bucket de 2h: 0 -> 00:00, 1 -> 02:00, ..., 11 -> 22:00
    "act_n": (5, 60, "int"),          # barras usadas para actividad (volumen) y ATR
    "act_k": (0.5, 2.5, "float"),     # umbral de actividad contenida (x mediana 250 barras)
    "hold_bars": (1, 20, "int"),      # barras de permanencia tras la entrada
    "stop_atr": (0.5, 5.0, "float"),  # distancia del stop en múltiplos de ATR
}


def indicators(df, hora_entrada, act_n, act_k, hold_bars, stop_atr):
    act_n = int(act_n)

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

    # ATR de las últimas act_n barras, conocido ANTES de la apertura de la barra
    # actual (se desplaza una barra para no usar la propia barra de entrada).
    atr = tr.rolling(act_n, min_periods=act_n).mean().shift(1)

    # Actividad reciente (media de volumen de las últimas act_n barras cerradas)
    vol_mean_recent = volume.rolling(act_n, min_periods=act_n).mean().shift(1)

    # Mediana de referencia de largo plazo (250 barras cerradas)
    vol_median_250 = volume.rolling(250, min_periods=max(30, act_n)).median().shift(1)

    activity_ratio = vol_mean_recent / vol_median_250

    entry_hour = (int(hora_entrada) * 2) % 24
    hour_match = (df.index.hour == entry_hour).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_mean_recent"] = vol_mean_recent
    out["vol_median_250"] = vol_median_250
    out["activity_ratio"] = activity_ratio
    out["hour_match"] = hour_match
    return out


def generate_signals(df, hora_entrada, act_n, act_k, hold_bars, stop_atr):
    act_n = int(act_n)
    hold_bars = int(hold_bars)

    ind = indicators(df, hora_entrada, act_n, act_k, hold_bars, stop_atr)

    candidate = (
        (ind["hour_match"] > 0.5)
        & ind["activity_ratio"].notna()
        & (ind["activity_ratio"] < act_k)
    ).values

    opens = df["open"].values
    lows = df["low"].values
    atr_vals = ind["atr"].values

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            stop_level = entry_price - stop_atr * atr_at_entry
            stop_hit = (not np.isnan(stop_level)) and (lows[i] < stop_level)
            time_hit = bars_in_position >= hold_bars
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
        else:
            if candidate[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = opens[i]
                atr_at_entry = atr_vals[i] if not np.isnan(atr_vals[i]) else 0.0
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits