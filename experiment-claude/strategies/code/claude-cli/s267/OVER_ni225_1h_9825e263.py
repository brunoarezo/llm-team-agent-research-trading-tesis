import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_tr": (1.0, 3.0, "float"),
    "hold_max": (2, 40, "int"),
}

# Cierre y apertura reales de la sesion de contado de Tokio (Nikkei 225):
# 09:00-15:00 JST, con pausa de mediodia. No se parametrizan: son un dato de
# calendario fijo de la bolsa, no un valor optimizable por el backtest.
TOKYO_CLOSE_HOUR = 15
TOKYO_OPEN_HOUR = 9


def _true_range(df):
    prev_close = df["close"].shift(1)
    range_hl = df["high"] - df["low"]
    range_hc = (df["high"] - prev_close).abs()
    range_lc = (df["low"] - prev_close).abs()
    return np.maximum(range_hl, np.maximum(range_hc, range_lc))


def indicators(df, atr_n, mult_tr, hold_max):
    tr = _true_range(df)
    # ATR medido solo con barras anteriores ya cerradas: la propia barra
    # actual se excluye de su promedio desplazando el resultado un paso mas.
    atr_prior = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    tr_atr_ratio = tr / atr_prior

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_bar = (hour == TOKYO_CLOSE_HOUR).astype(float)
    is_open_bar = (hour == TOKYO_OPEN_HOUR).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_prior"] = atr_prior
    out["tr_atr_ratio"] = tr_atr_ratio
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    return out


def generate_signals(df, atr_n, mult_tr, hold_max):
    ind = indicators(df, atr_n, mult_tr, hold_max)

    is_close_bar = ind["is_close_bar"] > 0.5
    is_open_bar = ind["is_open_bar"] > 0.5
    # Rango de la sesion ya cerrada no extremo: TR de la barra de cierre por
    # debajo de un multiplo del ATR de barras previas (sin usar la propia
    # barra en su propio promedio).
    range_ok = ind["true_range"] < (mult_tr * ind["atr_prior"])

    entries = (is_close_bar & range_ok).fillna(False)

    # Barras transcurridas desde la ultima entrada: calculo causal, solo usa
    # la propia serie de entradas hasta la barra actual (sin mirar al futuro).
    entry_groups = entries.cumsum()
    bars_since_entry = entries.groupby(entry_groups).cumcount()
    forced_exit = (entry_groups > 0) & (bars_since_entry >= hold_max)

    # Salida en la reapertura (primera barra de la sesion siguiente) o salida
    # forzada si la reapertura tarda demasiado (festivos).
    exits = (is_open_bar | forced_exit).fillna(False)
    exits = exits & (~entries)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits