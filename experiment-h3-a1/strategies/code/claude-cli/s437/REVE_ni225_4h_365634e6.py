import numpy as np
import pandas as pd
import math

# --------------------------------------------------------------------------
# Nota de diseño: la idea original sugiere 6 parámetros (incluyendo
# open_hour), pero el contrato permite como máximo 5 parámetros libres.
# open_hour se fija como constante (hora UTC en la que arranca la barra de
# 4h que contiene la apertura del contado en Tokio). No es un parámetro
# libre: cambia solo el "reloj" de la sesión, no la lógica de la señal, y
# dejarlo libre nos obligaría a sacrificar uno de los parámetros que sí
# determinan el tamaño/forma de la señal (caída, recuperación, tendencia,
# duración).
# --------------------------------------------------------------------------
OPEN_HOUR = 0  # hora UTC de inicio de la barra de apertura de Tokio en velas de 4h

PARAM_SPACE = {
    "drop_mult": (0.3, 2.5, "float"),
    "atr_len": (10, 80, "int"),
    "rec_frac": (0.05, 0.6, "float"),
    "trend_len": (100, 350, "int"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, drop_mult, atr_len, rec_frac, trend_len, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # True range y ATR causales (sin centrar, sin mirar al futuro)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Tendencia de fondo
    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    # Retorno log de la propia barra (caída de apertura en unidades de precio)
    log_ret = np.log(close / prev_close)

    # Fracción de rango recuperada dentro de la propia barra
    rng = (high - low)
    rng_frac = pd.Series(np.where(rng > 0, (close - low) / rng, np.nan), index=df.index)

    # Barra de apertura: la que arranca a la hora fija OPEN_HOUR (UTC)
    is_open_bar = pd.Series(df.index.hour == OPEN_HOUR, index=df.index)

    # Umbral de caída en unidades de volatilidad propia (ATR normalizado por precio)
    drop_threshold = -drop_mult * (atr / close)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma_trend": sma_trend,
            "log_ret": log_ret,
            "rng_frac": rng_frac,
            "prev_close": prev_close,
            "is_open_bar": is_open_bar.astype(float),
            "drop_threshold": drop_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_mult, atr_len, rec_frac, trend_len, hold_bars):
    ind = indicators(df, drop_mult, atr_len, rec_frac, trend_len, hold_bars)

    close = df["close"].to_numpy()
    n = len(df)

    is_open_bar = ind["is_open_bar"].to_numpy() > 0.5
    log_ret = ind["log_ret"].to_numpy()
    drop_threshold = ind["drop_threshold"].to_numpy()
    rng_frac = ind["rng_frac"].to_numpy()
    sma_trend = ind["sma_trend"].to_numpy()
    prev_close = ind["prev_close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    target_close = np.nan
    bars_held = 0
    hold_bars_int = int(round(hold_bars))

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_fill = (not math.isnan(target_close)) and (close[i] > target_close)
            cond_time = bars_held >= hold_bars_int
            if cond_fill or cond_time:
                exits[i] = True
                in_position = False
                target_close = np.nan
                bars_held = 0
            # mientras esté en posición no se evalúan nuevas entradas (sin pirámide)
            continue

        if not is_open_bar[i]:
            continue

        lr = log_ret[i]
        thr = drop_threshold[i]
        rf = rng_frac[i]
        sma = sma_trend[i]
        pc = prev_close[i]

        if math.isnan(lr) or math.isnan(thr) or math.isnan(rf) or math.isnan(sma) or math.isnan(pc):
            continue

        cond_drop = lr <= thr
        cond_recovery = rf > rec_frac
        cond_trend = close[i] > sma

        if cond_drop and cond_recovery and cond_trend:
            entries[i] = True
            in_position = True
            target_close = pc
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits