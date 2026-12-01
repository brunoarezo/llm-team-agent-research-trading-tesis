import pandas as pd
import numpy as np

# Ventana fija para la SMA de volumen de referencia (no es un parámetro libre:
# no afecta la lógica económica de la señal, solo normaliza la base de comparación)
VOL_WINDOW = 20
# Máximo de barras en posición (30min -> ~13 barras/día => ~1.5 días de exposición)
HOLD_BARS = 20
# Longitud fija del ATR usado para dimensionar el stop
ATR_LEN = 14

PARAM_SPACE = {
    "range_bars": (5, 30, "int"),      # nº de barras previas contra las que se mide el barrido
    "vol_mult": (1.0, 3.0, "float"),   # múltiplo de la SMA de volumen que define "cascada"
    "absorb_frac": (0.0, 1.0, "float"),# fracción del rango de la barra de barrido que debe recuperar el cierre
    "trend_len": (10, 50, "int"),      # longitud de la SMA de estructura (filtro de tendencia)
    "stop_mult": (0.5, 3.0, "float"),  # múltiplo de ATR por debajo del mínimo del barrido para el stop
}


def indicators(df, range_bars, vol_mult, absorb_frac, trend_len, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    low_prev = low.shift(1)
    high_prev = high.shift(1)
    close_prev = close.shift(1)
    volume_prev = volume.shift(1)

    # Mínimo de las 'range_bars' barras anteriores a la barra previa (sin incluir la barra previa)
    prior_low_min = low.shift(2).rolling(window=range_bars, min_periods=range_bars).min()

    # SMA de volumen medida hasta ANTES de la barra previa (no incluye su propio volumen)
    vol_sma_prev = volume.shift(2).rolling(window=VOL_WINDOW, min_periods=VOL_WINDOW).mean()

    # Estructura: SMA de cierres hasta la barra previa (no incluye la barra actual)
    trend_sma = close.rolling(window=trend_len, min_periods=trend_len).mean().shift(1)

    # Nivel de absorción dentro del rango de la barra previa
    rng_prev = high_prev - low_prev
    absorb_level = low_prev + absorb_frac * rng_prev

    # ATR(14) clásico (usa solo datos hasta la barra actual, cerrada)
    prev_close_full = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close_full).abs()
    tr3 = (low - prev_close_full).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=ATR_LEN, min_periods=ATR_LEN).mean()

    out = pd.DataFrame(index=df.index)
    out["low_prev"] = low_prev
    out["high_prev"] = high_prev
    out["close_prev"] = close_prev
    out["volume_prev"] = volume_prev
    out["prior_low_min"] = prior_low_min
    out["vol_sma_prev"] = vol_sma_prev
    out["trend_sma"] = trend_sma
    out["absorb_level"] = absorb_level
    out["atr"] = atr
    return out


def generate_signals(df, range_bars, vol_mult, absorb_frac, trend_len, stop_mult):
    ind = indicators(df, range_bars, vol_mult, absorb_frac, trend_len, stop_mult)

    sweep = ind["low_prev"] < ind["prior_low_min"]
    cascade = ind["volume_prev"] > (vol_mult * ind["vol_sma_prev"])
    absorption = ind["close_prev"] >= ind["absorb_level"]
    trend_ok = ind["close_prev"] > ind["trend_sma"]

    raw_entry = (sweep & cascade & absorption & trend_ok).fillna(False)

    close_vals = df["close"].to_numpy()
    high_prev_vals = ind["high_prev"].to_numpy()
    low_prev_vals = ind["low_prev"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    sweep_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            exit_cond = (
                close_vals[i] > sweep_high
                or bars_held >= HOLD_BARS
                or close_vals[i] < stop_level
            )
            if exit_cond:
                exits[i] = True
                in_position = False
        else:
            if (
                raw_entry_vals[i]
                and not np.isnan(high_prev_vals[i])
                and not np.isnan(low_prev_vals[i])
                and not np.isnan(atr_vals[i])
            ):
                entries[i] = True
                in_position = True
                entry_i = i
                sweep_high = high_prev_vals[i]
                stop_level = low_prev_vals[i] - stop_mult * atr_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s