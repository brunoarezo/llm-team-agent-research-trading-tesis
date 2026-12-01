import pandas as pd
import numpy as np

# --- Constantes fijas del mecanismo (no son parámetros libres) -------------
# Hora local de cierre de la sesión de contado de Xetra (17:30). Se asume
# que el índice del DataFrame está en hora local de la bolsa, con cada
# timestamp marcando el INICIO de la barra de 15min.
CLOSE_HOUR = 17
CLOSE_MINUTE = 30
# Ventana para la mediana de volumen "normal" por barra (idea original: 200)
VOLUME_MEDIAN_WINDOW = 200
# Distancia adicional del stop respecto a la entrada, en unidades de ATR
STOP_ATR_MULT = 1.0

PARAM_SPACE = {
    "L": (2, 8, "int"),
    "atr_period": (10, 40, "int"),
    "K": (0.5, 2.5, "float"),
    "exit_frac": (0.3, 0.9, "float"),
    "max_hold": (4, 24, "int"),
}


def _compute(df, L, atr_period, K, exit_frac, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # --- ATR(atr_period), disponible al INICIO de la barra actual --------
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)  # conocido antes de que empiece la barra actual

    # --- Tramo final de contado: retorno de las L barras previas al cierre
    # close.shift(1) = cierre de la última barra de contado (termina en el
    # cierre de Xetra). close.shift(1+L) = cierre L barras antes de esa.
    tramo_return = close.shift(1) - close.shift(1 + L)

    # --- Confirmación de volumen (flujo, no deriva vacía) -----------------
    tramo_vol_avg = volume.shift(1).rolling(L, min_periods=L).sum() / L
    median_vol = volume.shift(1).rolling(
        VOLUME_MEDIAN_WINDOW, min_periods=max(20, VOLUME_MEDIAN_WINDOW // 4)
    ).median()
    volume_ratio = tramo_vol_avg / median_vol

    # --- Barra de entrada: primera barra posterior al cierre de contado ---
    minute_of_day = df.index.hour * 60 + df.index.minute
    close_minute = CLOSE_HOUR * 60 + CLOSE_MINUTE
    is_first_post_close = pd.Series(minute_of_day == close_minute, index=df.index)

    # --- Señal de entrada ---------------------------------------------------
    valid = atr_prev.notna() & tramo_return.notna() & median_vol.notna() & (median_vol > 0)
    bearish_shock = tramo_return < (-K * atr_prev)
    vol_confirm = volume_ratio > 1.0

    entries = (is_first_post_close & bearish_shock & vol_confirm & valid).fillna(False)

    # --- Estado de la operación tras la entrada (para las salidas) --------
    entry_group = entries.cumsum()
    bars_in_group = df.groupby(entry_group).cumcount()
    bars_in_group = pd.Series(bars_in_group.values, index=df.index)

    entry_price = close.where(entries).ffill()
    tramo_abs_at_entry = tramo_return.abs().where(entries).ffill()
    atr_at_entry = atr_prev.where(entries).ffill()

    recovery_target = entry_price + exit_frac * tramo_abs_at_entry
    stop_level = entry_price - STOP_ATR_MULT * atr_at_entry

    has_active_group = entry_group > 0

    exit_recovery = (close >= recovery_target) & has_active_group
    exit_stop = (close <= stop_level) & has_active_group
    exit_time = (bars_in_group >= max_hold) & has_active_group

    exits = (exit_recovery | exit_stop | exit_time).fillna(False)

    ind = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "tramo_return": tramo_return,
            "volume_ratio": volume_ratio,
            "is_first_post_close": is_first_post_close.astype(float),
            "entry_price": entry_price,
            "recovery_target": recovery_target,
            "stop_level": stop_level,
            "bars_in_group": bars_in_group.astype(float),
        },
        index=df.index,
    )

    return ind, entries.astype(bool), exits.astype(bool)


def indicators(df, L, atr_period, K, exit_frac, max_hold):
    ind, _, _ = _compute(df, L, atr_period, K, exit_frac, max_hold)
    return ind


def generate_signals(df, L, atr_period, K, exit_frac, max_hold):
    _, entries, exits = _compute(df, L, atr_period, K, exit_frac, max_hold)
    return entries, exits