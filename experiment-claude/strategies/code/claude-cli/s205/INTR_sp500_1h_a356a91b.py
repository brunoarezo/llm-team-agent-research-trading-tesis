import numpy as np
import pandas as pd

# Hora UTC aproximada de cierre de la sesión de Wall Street (cierre forzoso).
# Es una convención fija del mercado, no un parámetro libre de la estrategia.
_US_CLOSE_HOUR = 21

PARAM_SPACE = {
    "hora_ini": (2, 11, "int"),      # hora UTC de inicio del tramo europeo
    "tramo_n": (2, 8, "int"),        # nº de horas que dura el tramo europeo
    "umbral_k": (0.1, 2.0, "float"), # multiplicador del ATR/tramo_n exigido al tramo
    "vol_lookback": (5, 40, "int"),  # sesiones previas para la media de tics del tramo
    "hold_bars": (1, 8, "int"),      # barras de 1h que se mantiene la posición
}


def _tramo_features(df, hora_ini, tramo_n, vol_lookback):
    """Construye, de forma causal, las series intradía del tramo europeo."""
    idx = df.index
    day_key = pd.Series(idx.normalize(), index=idx)
    hour = pd.Series(idx.hour, index=idx)

    tramo_mask = (hour >= hora_ini) & (hour < hora_ini + tramo_n)
    tramo_start_mask = tramo_mask & (hour == hora_ini)
    is_entry_bar = (hour == hora_ini + tramo_n)

    # Apertura del tramo: se fija en la primera barra del tramo y se
    # propaga hacia adelante SOLO con datos ya vistos (ffill causal).
    open_at_start = df["open"].where(tramo_start_mask)
    tramo_open = open_at_start.groupby(day_key).ffill()

    # Cierre "vivo" del tramo: último cierre observado dentro del tramo,
    # propagado hacia adelante (causal) hasta la barra de entrada.
    close_in_tramo = df["close"].where(tramo_mask)
    tramo_close = close_in_tramo.groupby(day_key).ffill()

    # Mínimo del tramo: mínimo acumulado (cummin, causal) dentro del tramo,
    # propagado hacia adelante para servir de nivel de invalidación.
    low_in_tramo = df["low"].where(tramo_mask)
    tramo_low_running = low_in_tramo.groupby(day_key).cummin()
    tramo_low = tramo_low_running.groupby(day_key).ffill()

    # Volumen de tics acumulado del tramo: suma acumulada (causal) que se
    # queda plana en cuanto el tramo termina (se suma 0 fuera del tramo).
    vol_in_tramo = df["volume"].where(tramo_mask, 0.0)
    tramo_vol_today = vol_in_tramo.groupby(day_key).cumsum()

    # Media histórica del volumen del tramo en las últimas `vol_lookback`
    # sesiones, usando SOLO días anteriores (shift(1) a nivel de día).
    daily_vol = tramo_vol_today.groupby(day_key).last()
    hist_avg_daily = daily_vol.shift(1).rolling(vol_lookback, min_periods=1).mean()
    tramo_vol_hist_avg = day_key.map(hist_avg_daily)

    tramo_return = tramo_close - tramo_open

    return {
        "is_entry_bar": is_entry_bar,
        "tramo_return": tramo_return,
        "tramo_low": tramo_low,
        "tramo_vol_today": tramo_vol_today,
        "tramo_vol_hist_avg": tramo_vol_hist_avg,
        "hour": hour,
    }


def indicators(df, hora_ini, tramo_n, umbral_k, vol_lookback, hold_bars):
    feats = _tramo_features(df, hora_ini, tramo_n, vol_lookback)

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    # Se usa el ATR conocido en la última barra del tramo (bar previa a la
    # de entrada), nunca el de la propia barra de entrada aun no cerrada.
    atr_ref = atr14.shift(1)

    umbral_min = umbral_k * atr_ref / tramo_n

    out = pd.DataFrame(index=df.index)
    out["tramo_return"] = feats["tramo_return"]
    out["atr_ref"] = atr_ref
    out["umbral_min"] = umbral_min
    out["tramo_vol_today"] = feats["tramo_vol_today"]
    out["tramo_vol_hist_avg"] = feats["tramo_vol_hist_avg"]
    out["tramo_low"] = feats["tramo_low"]
    out["is_entry_bar"] = feats["is_entry_bar"].astype(float)
    return out


def generate_signals(df, hora_ini, tramo_n, umbral_k, vol_lookback, hold_bars):
    ind = indicators(df, hora_ini, tramo_n, umbral_k, vol_lookback, hold_bars)
    feats = _tramo_features(df, hora_ini, tramo_n, vol_lookback)

    is_entry_bar = feats["is_entry_bar"]
    tramo_return = ind["tramo_return"]
    umbral_min = ind["umbral_min"]
    tramo_vol_today = ind["tramo_vol_today"]
    tramo_vol_hist_avg = ind["tramo_vol_hist_avg"]
    tramo_low = ind["tramo_low"]
    hour = feats["hour"]

    long_condition = (tramo_return > umbral_min) & (tramo_vol_today > tramo_vol_hist_avg)
    entries = (is_entry_bar & long_condition).fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de cada entrada (causal,
    # usa entradas pasadas, nunca futuras).
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Invalidación: el precio perfora el mínimo del tramo europeo.
    invalidation_exit = (df["close"] < tramo_low).fillna(False)

    # Cierre forzoso al final de la sesión americana.
    forced_close = hour >= _US_CLOSE_HOUR

    exits = (time_exit | invalidation_exit | forced_close).fillna(False).astype(bool)

    return entries, exits