import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "max_rango": (1.0, 10.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
    "ventana_eu_horas": (1, 6, "int"),
}

# Ventana fija de sesión asiática (horas, asumiendo índice en UTC o tiempo de servidor
# equivalente). No se parametriza para no exceder el máximo de 5 parámetros libres.
ASIA_INICIO_H = 0
ASIA_FIN_H = 7


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, atr_n):
    tr = _true_range(df)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _asian_range(df):
    idx = df.index
    dates = idx.normalize()
    hours = idx.hour

    in_asia = (hours >= ASIA_INICIO_H) & (hours < ASIA_FIN_H)

    high_masked = df["high"].where(in_asia)
    low_masked = df["low"].where(in_asia)

    # Acumulado causal dentro de cada día: max/min corridos usando solo barras
    # ya cerradas de la sesión asiática de ESE día.
    asian_high_running = high_masked.groupby(dates).cummax()
    asian_low_running = low_masked.groupby(dates).cummin()

    # Se propaga hacia adelante (solo hacia el futuro dentro del mismo día,
    # nunca hacia atrás) el último valor conocido para que esté disponible
    # durante la ventana europea posterior.
    asian_high = asian_high_running.groupby(dates).ffill()
    asian_low = asian_low_running.groupby(dates).ffill()

    return asian_high, asian_low, dates


def indicators(df, atr_n, max_rango, stop_atr, hold_bars, ventana_eu_horas):
    atr = _atr(df, atr_n)
    asian_high, asian_low, _ = _asian_range(df)
    asian_mid = (asian_high + asian_low) / 2.0
    asian_width = asian_high - asian_low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_mid"] = asian_mid
    out["asian_width"] = asian_width
    out["rango_umbral"] = max_rango * atr
    return out


def generate_signals(df, atr_n, max_rango, stop_atr, hold_bars, ventana_eu_horas):
    ind = indicators(df, atr_n, max_rango, stop_atr, hold_bars, ventana_eu_horas)

    idx = df.index
    dates = idx.normalize()
    hours = idx.hour

    in_europe = (hours >= ASIA_FIN_H) & (hours < ASIA_FIN_H + ventana_eu_horas)

    asian_low = ind["asian_low"]
    asian_mid = ind["asian_mid"]
    asian_width = ind["asian_width"]
    atr = ind["atr"]

    valid = asian_low.notna() & atr.notna()

    rango_estrecho = valid & (asian_width < (max_rango * atr))
    perforacion = (df["low"] < asian_low) & (df["close"] > asian_low)

    entry_condition = in_europe & perforacion & rango_estrecho & valid

    # Solo una entrada por día: se queda con la primera ocurrencia dentro del día.
    entry_cum = entry_condition.groupby(dates).cumsum()
    entries = entry_condition & (entry_cum == 1)

    n = len(df)
    exits = pd.Series(False, index=idx)

    close_arr = df["close"].values
    entries_arr = entries.values
    mid_arr = asian_mid.values
    atr_arr = atr.values

    in_position = False
    entry_i = -1
    entry_price = np.nan
    entry_atr = np.nan
    entry_mid = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_target = close_arr[i] > entry_mid
            hit_time = bars_held >= hold_bars
            hit_stop = close_arr[i] < (entry_price - stop_atr * entry_atr)
            if hit_target or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_i = i
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            entry_mid = mid_arr[i]

    return entries, exits