import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Carry premium overnight en NZDUSD, capturado sobre el corte de rollover
# de las 17:00 ET (aprox. hora 22 UTC en barras de 2h). Se entra largo en la
# barra que cierra justo antes del corte, condicionado a tendencia alcista de
# fondo (SMA lenta) y a que la volatilidad reciente no esté en régimen de
# estrés (ATR corto vs. su mediana de largo plazo). Salida por tiempo fijo
# (hold_bars barras después de la entrada) o por corte de cola de emergencia.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),          # SMA lenta de tendencia de fondo
    "atr_n": (5, 30, "int"),           # ventana ATR corta (régimen reciente)
    "atr_mult": (1.0, 4.0, "float"),   # multiplicador filtro vol / stop
    "hold_bars": (1, 3, "int"),        # nº de barras de 2h que se mantiene la posición
    "atr_median_n": (20, 200, "int"),  # ventana mediana de largo plazo del ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    tr = pd.concat([a, b, c], axis=1).max(axis=1)
    return tr


def indicators(df, ma_n, atr_n, atr_mult, hold_bars, atr_median_n):
    close = df["close"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_long_median = atr.rolling(atr_median_n, min_periods=atr_median_n).median()
    atr_ratio = atr / atr_long_median

    rollover_hour_flag = (df.index.hour == 22).astype(int)

    out = pd.DataFrame(
        {
            "sma": sma,
            "tr": tr,
            "atr": atr,
            "atr_long_median": atr_long_median,
            "atr_ratio": atr_ratio,
            "rollover_hour_flag": rollover_hour_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, atr_n, atr_mult, hold_bars, atr_median_n):
    ind = indicators(df, ma_n, atr_n, atr_mult, hold_bars, atr_median_n)

    close = df["close"].values
    low = df["low"].values
    sma = ind["sma"].values
    atr = ind["atr"].values
    atr_long_median = ind["atr_long_median"].values
    hour_flag = ind["rollover_hour_flag"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    stop_level = -np.inf

    for i in range(n):
        c = close[i]

        # --- gestión de salida de una posición ya abierta (con la barra i ya cerrada) ---
        if in_position:
            bars_held += 1
            hit_stop = c < stop_level
            hit_hold = bars_held >= hold_bars
            if hit_stop or hit_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf

        # --- evaluación de entrada solo si está plano ---
        if not in_position:
            cond_hour = hour_flag[i] == 1
            sma_i = sma[i]
            atr_i = atr[i]
            atr_med_i = atr_long_median[i]

            cond_trend = cond_hour and not math.isnan(sma_i) and c > sma_i
            cond_vol = (
                cond_hour
                and not math.isnan(atr_i)
                and not math.isnan(atr_med_i)
                and atr_med_i > 0
                and atr_i <= atr_mult * atr_med_i
            )

            if cond_hour and cond_trend and cond_vol:
                entries[i] = True
                in_position = True
                bars_held = 0
                safe_atr = atr_i if not math.isnan(atr_i) else 0.0
                stop_level = low[i] - atr_mult * safe_atr

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits