import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Prima de continuación del quiebre de rango asiático — GBPJPY 1h
#
# Tesis: durante 00:00-07:00 UTC el flujo dominante en GBPJPY es cobertura
# real japonesa (sin intención direccional) -> rango. Al entrar Londres el
# marginal cambia (flujo especulativo de GBP), y si ese rango asiático era
# estrecho (energía comprimida) el quiebre alcista tiene continuación.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),          # ventana del ATR usado como margen de ruptura
    "k_atr": (0.1, 3.0, "float"),          # múltiplo de ATR exigido por encima del máximo asiático
    "range_lookback_days": (5, 40, "int"), # días para la mediana histórica de amplitud asiática
    "hold_max": (2, 24, "int"),            # barras máximas en la operación
}

_ASIAN_START_HOUR = 0
_ASIAN_END_HOUR = 7      # el rango asiático usa barras con hour < 7 (00:00..06:00 cerradas)
_SESSION_CLOSE_HOUR = 21 # salida forzada, sin overnight


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_period, k_atr, range_lookback_days, hold_max):
    hour = df.index.hour
    day_key = df.index.normalize()

    asian_mask = hour < _ASIAN_END_HOUR

    # Máximo/mínimo del rango asiático, construidos de forma causal:
    # dentro de la sesión asiática es un máximo/mínimo acumulado (solo pasado),
    # y fuera de ella se mantiene fijo (ffill) con el último valor cerrado.
    high_masked = df["high"].where(asian_mask)
    low_masked = df["low"].where(asian_mask)

    asian_high = high_masked.groupby(day_key).cummax()
    asian_high = asian_high.groupby(day_key).ffill()

    asian_low = low_masked.groupby(day_key).cummin()
    asian_low = asian_low.groupby(day_key).ffill()

    asian_amp = asian_high - asian_low

    # ATR causal (rolling sobre barras cerradas)
    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Mediana histórica de la amplitud asiática, calculada SOLO con días
    # anteriores al actual (shift(1) sobre la serie diaria) -> sin lookahead.
    daily_amp = asian_amp.groupby(day_key).last()
    min_periods = max(2, range_lookback_days // 2)
    median_hist_daily = (
        daily_amp.rolling(range_lookback_days, min_periods=min_periods)
        .median()
        .shift(1)
    )
    median_hist = pd.Series(
        median_hist_daily.reindex(day_key).values, index=df.index
    )

    threshold = asian_high + k_atr * atr

    out = pd.DataFrame(
        {
            "hour": hour,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_amp": asian_amp,
            "atr": atr,
            "breakout_threshold": threshold,
            "median_hist_amp": median_hist,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_atr, range_lookback_days, hold_max):
    ind = indicators(df, atr_period, k_atr, range_lookback_days, hold_max)
    day_key = df.index.normalize()

    hour = ind["hour"]
    after_asian = hour >= _ASIAN_END_HOUR
    compressed = ind["asian_amp"] < ind["median_hist_amp"]

    raw_cond = (
        after_asian
        & ind["median_hist_amp"].notna()
        & compressed
        & (df["close"] > ind["breakout_threshold"])
    )
    raw_cond = raw_cond.fillna(False)

    # Solo la primera barra del día que cumple la condición dispara entrada.
    cond_cumsum = raw_cond.groupby(day_key).cumsum()
    entries = raw_cond & (cond_cumsum == 1)

    # Salidas:
    # (a) fallo del quiebre: cierre por debajo del máximo del rango asiático
    fail_breakout = (df["close"] < ind["asian_high"]).fillna(False)
    # (b) hold_max barras desde la entrada (shift hacia delante = solo pasado)
    exit_hold = entries.shift(hold_max).fillna(False).astype(bool)
    # (c) cierre del día a las 21:00 UTC, sin overnight
    day_close_forced = hour == _SESSION_CLOSE_HOUR

    exits = fail_breakout | exit_hold | day_close_forced

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits