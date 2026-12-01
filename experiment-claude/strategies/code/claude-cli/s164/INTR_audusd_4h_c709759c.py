import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Patrón de calendario AUDUSD 4h: compra al arranque de semana tras un cierre
# semanal débil (venta forzada de fin de semana por reducción de riesgo).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "pos_thr": (0.20, 0.60, "float"),   # umbral de "debilidad": cierre semanal en el X% inferior del rango
    "rng_atr": (0.50, 3.00, "float"),   # rango semanal mínimo exigido, en múltiplos de ATR(4h)
    "hold_bars": (2, 15, "int"),        # barras de 4h que se mantiene la posición
    "stop_atr": (1.00, 5.00, "float"),  # distancia del stop, en múltiplos de ATR, bajo el precio de entrada
    "atr_period": (5, 30, "int"),       # periodo del ATR de 4h usado tanto para el filtro de rango como para el stop
}


def _week_id(df):
    # "Semana de trading" domingo->viernes: sumamos 1 día antes de leer la
    # semana ISO para que las barras del domingo (día 7 ISO) se agrupen con
    # la semana que arranca, no con la que acaba de cerrar el viernes.
    shifted_index = df.index + pd.Timedelta(days=1)
    iso = shifted_index.isocalendar()
    raw_week_id = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    return pd.Series(raw_week_id.values, index=df.index)


def indicators(df, pos_thr, rng_atr, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    week_id = _week_id(df)

    # Máximo/mínimo acumulado DENTRO de la semana en curso: en cada barra usa
    # solo información de esa semana hasta esa barra (causal). Solo coincide
    # con el rango total de la semana cuando la barra es la última (viernes).
    week_high_running = high.groupby(week_id).cummax()
    week_low_running = low.groupby(week_id).cummin()
    week_range_running = week_high_running - week_low_running
    safe_range = week_range_running.replace(0.0, np.nan)
    pos_running = (close - week_low_running) / safe_range

    is_new_week_start = (week_id != week_id.shift(1)).astype(int)

    # Al llegar a la primera barra de la nueva semana, shift(1) recupera el
    # pos/rango "final" que quedó congelado en la última barra (viernes) de
    # la semana anterior, y el ATR conocido en ese mismo cierre.
    prev_week_pos = pos_running.shift(1)
    prev_week_range = week_range_running.shift(1)
    atr_at_close = atr.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["week_id"] = week_id
    out["week_high_running"] = week_high_running
    out["week_low_running"] = week_low_running
    out["week_range_running"] = week_range_running
    out["pos_running"] = pos_running
    out["is_new_week_start"] = is_new_week_start
    out["prev_week_pos"] = prev_week_pos
    out["prev_week_range"] = prev_week_range
    out["atr_at_close"] = atr_at_close
    return out


def generate_signals(df, pos_thr, rng_atr, hold_bars, stop_atr, atr_period):
    ind = indicators(df, pos_thr, rng_atr, hold_bars, stop_atr, atr_period)

    entries = (
        (ind["is_new_week_start"] == 1)
        & (ind["prev_week_pos"] < pos_thr)
        & (ind["prev_week_range"] > rng_atr * ind["atr_at_close"])
    ).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].to_numpy()
    low_vals = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entry_positions = np.flatnonzero(entries.to_numpy())
    hold_bars_int = int(hold_bars)

    for pos in entry_positions:
        last_pos = min(pos + hold_bars_int, n - 1)
        atr_entry = atr_vals[pos]
        exit_pos = last_pos

        if np.isfinite(atr_entry):
            entry_price = close_vals[pos]
            stop_level = entry_price - stop_atr * atr_entry
            for j in range(pos + 1, last_pos + 1):
                if low_vals[j] <= stop_level:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits