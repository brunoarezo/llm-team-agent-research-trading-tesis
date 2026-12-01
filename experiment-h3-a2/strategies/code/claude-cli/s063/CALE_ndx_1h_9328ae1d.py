import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (5, 30, "int"),      # dias para la media de rango diario "normal"
    "k_range": (1.0, 3.0, "float"), # multiplo de esa media que define un dia "extremo"
    "n_atr": (5, 30, "int"),        # dias para el ATR diario usado en el stop
    "k_stop": (1.0, 4.0, "float"),  # multiplo de ATR para el stop overnight
}

# Convencion asumida para las barras horarias: timestamp = fin del periodo.
# CLOSE_HOUR = barra cuyo cierre coincide con el cierre de la sesion de contado (16:00).
# OPEN_HOUR  = primera barra completa tras la reapertura de la sesion de contado (~9:30 -> 10:00).
# Son limites de calendario, no hiperparametros libres: no cambian la logica de la tesis.
CLOSE_HOUR = 16
OPEN_HOUR = 10


def _daily_stats(df, n_range, n_atr):
    daily = df.resample("D").agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    daily = daily.dropna(subset=["high", "low", "close"])

    daily_range = daily["high"] - daily["low"]
    # media de rango de los ultimos n_range dias, EXCLUYENDO el dia en curso
    avg_range_prev = daily_range.shift(1).rolling(n_range, min_periods=n_range).mean()

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # ATR de los ultimos n_atr dias, EXCLUYENDO el dia en curso
    atr_prev = tr.shift(1).rolling(n_atr, min_periods=n_atr).mean()

    return avg_range_prev, atr_prev


def indicators(df, n_range, k_range, n_atr, k_stop):
    out = pd.DataFrame(index=df.index)

    date_key = df.index.normalize()

    avg_range_prev, atr_prev = _daily_stats(df, n_range, n_atr)
    out["avg_range_prev"] = avg_range_prev.reindex(date_key).to_numpy()
    out["atr_prev"] = atr_prev.reindex(date_key).to_numpy()

    # rango del dia en curso, acumulado de forma causal (solo usa barras ya vistas)
    day_high_so_far = df.groupby(date_key)["high"].cummax()
    day_low_so_far = df.groupby(date_key)["low"].cummin()
    out["day_range_so_far"] = (day_high_so_far - day_low_so_far).to_numpy()

    out["range_ratio"] = out["day_range_so_far"] / out["avg_range_prev"]

    hour = df.index.hour
    is_close_bar = pd.Series(hour == CLOSE_HOUR, index=df.index)
    is_open_bar = pd.Series(hour == OPEN_HOUR, index=df.index)

    calm_day = out["day_range_so_far"] <= (k_range * out["avg_range_prev"])
    entry_candidate = is_close_bar & calm_day & out["avg_range_prev"].notna()

    entry_price = pd.Series(np.where(entry_candidate, df["close"], np.nan), index=df.index)
    entry_price_ffill = entry_price.ffill()

    entry_atr = pd.Series(np.where(entry_candidate, out["atr_prev"], np.nan), index=df.index)
    entry_atr_ffill = entry_atr.ffill()

    out["entry_price_ffill"] = entry_price_ffill
    out["entry_atr_ffill"] = entry_atr_ffill
    out["stop_level"] = entry_price_ffill - k_stop * entry_atr_ffill

    out["entry_candidate"] = entry_candidate.astype(float)
    out["open_bar"] = is_open_bar.astype(float)

    return out


def generate_signals(df, n_range, k_range, n_atr, k_stop):
    ind = indicators(df, n_range, k_range, n_atr, k_stop)

    entries = ind["entry_candidate"] >= 0.5

    is_open_bar = ind["open_bar"] >= 0.5
    stop_hit = df["close"] < ind["stop_level"]

    exits = is_open_bar | stop_hit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits