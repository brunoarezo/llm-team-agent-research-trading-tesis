import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k_rango": (0.8, 2.5, "float"),
    "ventana_tendencia": (20, 80, "int"),
    "tol_tendencia": (0.0, 2.0, "float"),
    "hold_bars": (3, 15, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_period, k_rango, ventana_tendencia, tol_tendencia, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    # Minimo del dia habil anterior: minimo diario desplazado un dia
    daily_low = low.groupby(day_series).min()
    daily_low_prev = daily_low.shift(1)
    low_prev = day_series.map(daily_low_prev)

    rango_barra = high - low
    sma_tendencia = close.rolling(ventana_tendencia, min_periods=ventana_tendencia).mean()
    umbral_tendencia = sma_tendencia - tol_tendencia * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["low_prev"] = low_prev
    out["rango_barra"] = rango_barra
    out["sma_tendencia"] = sma_tendencia
    out["umbral_tendencia"] = umbral_tendencia
    out["barrido"] = (low < low_prev).astype(float)
    out["agotamiento"] = (close > low_prev).astype(float)
    out["regimen"] = (rango_barra >= k_rango * atr).astype(float)
    out["no_tendencia_bajista"] = (close > umbral_tendencia).astype(float)
    out["dia"] = day_series.astype("int64")

    return out


def generate_signals(df, atr_period, k_rango, ventana_tendencia, tol_tendencia, hold_bars):
    ind = indicators(df, atr_period, k_rango, ventana_tendencia, tol_tendencia, hold_bars)

    cond_a = df["low"] < ind["low_prev"]
    cond_b = df["close"] > ind["low_prev"]
    cond_c = ind["rango_barra"] >= k_rango * ind["atr"]
    cond_d = df["close"] > ind["umbral_tendencia"]

    valid = ind["low_prev"].notna() & ind["atr"].notna() & ind["sma_tendencia"].notna()

    señal_barra = cond_a & cond_b & cond_c & cond_d & valid

    # Entrar en la apertura de la barra siguiente a la señal
    entries = señal_barra.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    day_arr = ind["dia"].values
    exits = pd.Series(False, index=df.index)

    exit_positions = set()
    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        target_pos = pos + hold_bars
        # Cierre forzado al final de la sesion del dia de entrada:
        # buscar la ultima barra cuyo dia == dia de la barra de entrada
        current_day = day_arr[pos]
        last_same_day_pos = pos
        j = pos
        while j < n and day_arr[j] == current_day:
            last_same_day_pos = j
            j += 1
        exit_pos = min(target_pos, last_same_day_pos)
        exit_pos = min(exit_pos, n - 1)
        exit_positions.add(exit_pos)

    if exit_positions:
        exits.iloc[list(exit_positions)] = True

    return entries, exits