import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_referencia": (0, 23, "int"),
    "hora_entrada": (0, 23, "int"),
    "k": (0.3, 3.0, "float"),
    "hold_bars": (1, 12, "int"),
    "ventana_vol": (10, 40, "int"),
}

_ATR_PERIOD = 14


def indicators(df, hora_referencia, hora_entrada, k, hold_bars, ventana_vol):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    hour = df.index.hour

    # --- ATR(14) en logaritmo (rango verdadero sobre precios logarítmicos) ---
    log_close = np.log(close)
    log_high = np.log(high)
    log_low = np.log(low)
    prev_log_close = log_close.shift(1)

    tr1 = log_high - log_low
    tr2 = (log_high - prev_log_close).abs()
    tr3 = (log_low - prev_log_close).abs()
    true_range_log = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_log = true_range_log.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    atr_log_prev = atr_log.shift(1)  # valor ya cerrado antes de la barra actual

    ref_mask = hour == hora_referencia
    entry_mask = hour == hora_entrada

    # Último cierre conocido en la hora_referencia (solo información pasada: ffill hacia adelante)
    ref_close_known = close.where(ref_mask).ffill()

    # Retorno nocturno: desde el cierre de referencia (día anterior) hasta el
    # cierre de la barra inmediatamente anterior a hora_entrada (día actual).
    prev_close = close.shift(1)
    ref_close_prev = ref_close_known.shift(1)
    night_return = np.log(prev_close) - np.log(ref_close_prev)

    threshold = -k * atr_log_prev

    # Volumen de tics acumulado del tramo nocturno: desde la barra de
    # referencia (excluida) hasta la barra anterior a hora_entrada (incluida).
    night_span = int((hora_entrada - hora_referencia - 1) % 24 + 1)
    night_vol = volume.shift(1).rolling(night_span, min_periods=night_span).sum()

    # Mediana de los últimos `ventana_vol` tramos nocturnos, muestreada solo
    # en las barras de entrada (una por día) y usando exclusivamente noches
    # previas ya cerradas (shift(1) antes de la mediana).
    night_vol_entry_only = night_vol[entry_mask]
    night_vol_hist_median_only = (
        night_vol_entry_only.shift(1).rolling(ventana_vol, min_periods=ventana_vol).median()
    )
    night_vol_hist_median = night_vol_hist_median_only.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["night_return"] = night_return
    out["atr_log"] = atr_log_prev
    out["threshold"] = threshold
    out["night_vol"] = night_vol
    out["night_vol_median"] = night_vol_hist_median
    out["ref_close"] = ref_close_known
    return out


def generate_signals(df, hora_referencia, hora_entrada, k, hold_bars, ventana_vol):
    ind = indicators(df, hora_referencia, hora_entrada, k, hold_bars, ventana_vol)
    hour = df.index.hour
    entry_mask = pd.Series(hour == hora_entrada, index=df.index)

    cond_a = ind["night_return"] < ind["threshold"]  # arrastre nocturno negativo relevante
    cond_b = ind["night_vol"] < ind["night_vol_median"]  # libro delgado (poca actividad de tics)

    entries = (entry_mask & cond_a & cond_b).fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de la entrada.
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el cierre recupera por completo el arrastre nocturno,
    # es decir, supera el cierre de referencia previo a hora_referencia.
    recovery_exit = (df["close"] > ind["ref_close"]).fillna(False)

    exits = (time_exit | recovery_exit).fillna(False).astype(bool)

    return entries, exits