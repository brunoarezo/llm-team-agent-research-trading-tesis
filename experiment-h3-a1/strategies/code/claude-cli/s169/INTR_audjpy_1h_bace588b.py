import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ref": (4, 12, "int"),        # hora del día (referencia: apertura de Londres, ~8)
    "L": (1, 8, "int"),             # barras de la ventana de Tokio ya cerrada
    "ret_min": (0.0005, 0.004, "float"),   # umbral de retorno acumulado (0.15% de referencia)
    "vol_mult": (0.7, 1.8, "float"),       # múltiplo de volumen de tics vs media horaria
    "hold_bars": (1, 10, "int"),    # barras de permanencia en la operación
}


def indicators(df, h_ref, L, ret_min, vol_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hours = df.index.hour

    # Retorno acumulado de las L barras cerradas justo antes de la barra actual
    # (ventana de Tokio ya cerrada al llegar a la barra h_ref).
    ret_L = close.shift(1) / close.shift(1 + L) - 1.0

    # Volumen medio de tics para la misma hora del día en las últimas 20 sesiones,
    # excluyendo siempre la barra actual (shift(1) antes del rolling).
    vol_df = pd.DataFrame({"volume": volume.values, "hour": hours}, index=df.index)
    vol_avg_hour = vol_df.groupby("hour")["volume"].transform(
        lambda s: s.shift(1).rolling(window=20, min_periods=20).mean()
    )
    vol_ratio = volume / vol_avg_hour

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["ret_L"] = ret_L
    out["vol_avg_hour"] = vol_avg_hour
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, h_ref, L, ret_min, vol_mult, hold_bars):
    ind = indicators(df, h_ref, L, ret_min, vol_mult, hold_bars)
    close = df["close"]

    # Umbral de stop fijo (-0.35%), no es un parámetro libre: forma parte de la
    # definición de la regla de salida, no de la búsqueda de hiperparámetros.
    STOP_LOSS = 0.0035

    is_h_ref = ind["hour"] == h_ref
    cond_ret = ind["ret_L"] > ret_min          # positivo y por encima del umbral
    cond_vol = ind["vol_ratio"] > vol_mult

    entries = (is_h_ref & cond_ret & cond_vol).fillna(False).astype(bool)

    # Precio de entrada vigente (arrastrado desde la última entrada, causal).
    entry_price = close.where(entries).ffill()
    ret_since_entry = close / entry_price - 1.0

    # Salida programada hold_bars después de la entrada.
    exit_scheduled = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada por caída del retorno acumulado desde la entrada.
    stop_exit = (ret_since_entry < -STOP_LOSS).fillna(False)

    exits = (exit_scheduled | stop_exit).fillna(False).astype(bool)

    return entries, exits