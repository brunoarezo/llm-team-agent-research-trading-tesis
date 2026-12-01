import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# IDEA: Prima de iliquidez de la banda muerta del mediodía americano
# ---------------------------------------------------------------------------
# Todas las ventanas/estadísticos usados para decidir una entrada en la barra
# t se calculan EXCLUSIVAMENTE con información disponible al abrir la barra t:
#   - El volumen medio "normal" de cada hora del día se calcula con un
#     promedio móvil de las ocurrencias PASADAS de esa misma hora
#     (shift(1) + rolling), nunca con la ocurrencia actual.
#   - El umbral de tercil inferior se calcula, para cada fecha, comparando
#     las 24 series horarias ya desplazadas (cada una usa solo datos de días
#     anteriores), así que combinarlas en una misma fecha no introduce futuro.
#   - Las condiciones de la barra previa (rango, volumen, cuerpo) usan
#     exclusivamente datos de t-1 y anteriores.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "range_mult": (1.0, 4.0, "float"),       # expansión mínima de rango de la barra previa
    "hold_bars": (2, 24, "int"),             # barras máximas en posición
    "stop_atr": (0.5, 4.0, "float"),         # stop en múltiplos de ATR(24)
    "vol_lookback_days": (20, 90, "int"),    # historia (en días/ocurrencias) para el volumen medio por hora
    "lookback_bars": (20, 80, "int"),        # barras usadas para medianas de rango/volumen
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, range_mult, hold_bars, stop_atr, vol_lookback_days, lookback_bars):
    out = pd.DataFrame(index=df.index)

    hour = df.index.hour
    date = df.index.normalize()

    # --- volumen medio histórico por hora del día (estrictamente causal) ---
    # Para cada hora, usamos solo ocurrencias PASADAS de esa hora (shift(1)
    # dentro del grupo), con ventana de vol_lookback_days ocurrencias.
    min_p = max(5, vol_lookback_days // 3)
    avg_vol_by_hour = (
        df.groupby(hour)["volume"]
        .transform(lambda s: s.shift(1).rolling(vol_lookback_days, min_periods=min_p).mean())
    )
    out["avg_vol_by_hour"] = avg_vol_by_hour

    # --- umbral de tercil inferior por fecha ---
    # Cada columna (hora) de la tabla pivote ya está desplazada: en la fecha D
    # solo contiene información hasta D-1. Comparar las 24 horas de la misma
    # fecha D no mira al futuro.
    tmp = pd.DataFrame({"date": date, "hour": hour, "avg": avg_vol_by_hour})
    pivot = tmp.pivot_table(index="date", columns="hour", values="avg", aggfunc="first")
    tercile_thresh_by_date = pivot.quantile(1.0 / 3.0, axis=1)
    tercile_thresh = date.map(tercile_thresh_by_date)
    out["tercile_threshold"] = tercile_thresh.values

    low_activity_window = (avg_vol_by_hour <= pd.Series(tercile_thresh.values, index=df.index))
    low_activity_window = low_activity_window.fillna(False)
    out["low_activity_window"] = low_activity_window.astype(float)

    # --- condiciones de la barra previa (t-1), causales ---
    rng = df["high"] - df["low"]
    prev_range = rng.shift(1)
    prev_open = df["open"].shift(1)
    prev_close = df["close"].shift(1)
    prev_volume = df["volume"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    min_p2 = max(5, lookback_bars // 3)
    median_range_lb = rng.shift(2).rolling(lookback_bars, min_periods=min_p2).median()
    median_volume_lb = df["volume"].shift(2).rolling(lookback_bars, min_periods=min_p2).median()

    out["prev_range"] = prev_range
    out["median_range_lookback"] = median_range_lb
    out["prev_volume"] = prev_volume
    out["median_volume_lookback"] = median_volume_lb
    out["prev_bearish"] = (prev_close < prev_open).astype(float)
    out["range_expansion_ratio"] = prev_range / median_range_lb

    # --- ATR(24), conocido al abrir la barra (usa hasta la barra previa) ---
    tr = _true_range(df)
    atr24 = tr.rolling(24, min_periods=10).mean()
    atr_known = atr24.shift(1)
    out["atr24_known"] = atr_known

    # nivel de recuperación (punto medio del rango de la barra previa a la entrada)
    out["prev_midpoint"] = (prev_high + prev_low) / 2.0

    return out


def generate_signals(df, range_mult, hold_bars, stop_atr, vol_lookback_days, lookback_bars):
    ind = indicators(df, range_mult, hold_bars, stop_atr, vol_lookback_days, lookback_bars)

    low_activity_window = ind["low_activity_window"] > 0.5
    prev_bearish = ind["prev_bearish"] > 0.5
    range_expansion = ind["prev_range"] > (range_mult * ind["median_range_lookback"])
    prev_volume = ind["prev_volume"]
    median_volume_lb = ind["median_volume_lookback"]
    volume_not_expanding = prev_volume < median_volume_lb

    entries = (
        low_activity_window
        & prev_bearish
        & range_expansion
        & volume_not_expanding
    ).fillna(False)

    # ------------------------------------------------------------------
    # Salidas: time-stop (hold_bars), recuperación del punto medio de la
    # barra previa a la entrada, o stop en stop_atr*ATR(24). Todo se
    # referencia a valores FIJOS tomados en la barra de entrada (conocidos
    # en ese momento) y se propaga hacia adelante solo dentro de la
    # operación en curso -> no usa información futura.
    # ------------------------------------------------------------------
    trade_id = entries.cumsum()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bars_since_entry.groupby(trade_id).transform(lambda s: s - s.iloc[0])
    in_trade = trade_id > 0

    entry_midpoint = ind["prev_midpoint"].where(entries).ffill()
    entry_open_price = df["open"].where(entries).ffill()
    entry_atr = ind["atr24_known"].where(entries).ffill()

    within_hold = in_trade & (bars_since_entry <= hold_bars)
    after_entry_bar = bars_since_entry > 0

    exit_time = within_hold & after_entry_bar & (bars_since_entry == hold_bars)
    exit_recovery = (
        within_hold
        & after_entry_bar
        & (df["close"] >= entry_midpoint)
    )
    stop_level = entry_open_price - stop_atr * entry_atr
    exit_stop = (
        within_hold
        & after_entry_bar
        & (df["low"] <= stop_level)
    )

    exits = (exit_time | exit_recovery | exit_stop).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits