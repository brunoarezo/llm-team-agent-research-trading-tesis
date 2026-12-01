import pandas as pd
import numpy as np

# --- Constantes estructurales fijas (no son parámetros libres) -----------
# Hora (en la hora del índice, se asume UTC u hora consistente del proveedor
# de datos) que representa el cierre de la sesión de contado de Nueva York.
HORA_REF = 21
# Número de barras de 1h tras HORA_REF durante las que el libro de EURJPY
# está en su tramo más iliquido (cierre NY -> apertura de profundidad Tokio).
VENTANA = 4

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "disloc_min": (0.3, 2.5, "float"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, disloc_min, vol_max, hold_bars, stop_atr):
    close = df["close"]
    hour = df.index.hour

    atr = _atr(df, atr_n)
    atr_median = atr.rolling(250, min_periods=50).median()
    vol_ratio = atr / atr_median

    # Ancla: cierre de la última barra cuya hora fue HORA_REF (cierre NY),
    # propagada hacia adelante solo con información pasada (ffill causal).
    is_ref_bar = pd.Series(hour == HORA_REF, index=df.index)
    ref = close.where(is_ref_bar).ffill()

    # Barras transcurridas desde la última barra de referencia.
    ref_grp = is_ref_bar.cumsum()
    bars_since_ref = df.groupby(ref_grp).cumcount()
    has_ref = ref_grp > 0
    in_window = has_ref & (bars_since_ref >= 1) & (bars_since_ref <= VENTANA)

    # Desplazamiento normalizado por ATR respecto al ancla de cierre NY.
    disloc = (close - ref) / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_ratio"] = vol_ratio
    out["ref"] = ref
    out["bars_since_ref"] = bars_since_ref.astype(float).where(has_ref)
    out["in_window"] = in_window.astype(float)
    out["disloc"] = disloc
    out["disloc_min_umbral"] = -float(disloc_min)
    out["vol_max_umbral"] = float(vol_max) * atr_median
    return out


def generate_signals(df, atr_n, disloc_min, vol_max, hold_bars, stop_atr):
    close = df["close"]
    hour = df.index.hour

    atr = _atr(df, atr_n)
    atr_median = atr.rolling(250, min_periods=50).median()

    is_ref_bar = pd.Series(hour == HORA_REF, index=df.index)
    ref = close.where(is_ref_bar).ffill()

    ref_grp = is_ref_bar.cumsum()
    bars_since_ref = df.groupby(ref_grp).cumcount()
    has_ref = ref_grp > 0
    in_window = has_ref & (bars_since_ref >= 1) & (bars_since_ref <= VENTANA)

    disloc = (close - ref) / atr
    vol_ok = atr <= (vol_max * atr_median)

    entries = in_window & (disloc <= -disloc_min) & vol_ok
    entries = entries.fillna(False).astype(bool)

    # --- Salidas: temporal, por recuperación del ancla, o por stop --------
    entry_price = close.where(entries).ffill()
    ref_at_entry = ref.where(entries).ffill()
    atr_at_entry = atr.where(entries).ffill()

    entry_grp = entries.cumsum()
    bars_since_entry = df.groupby(entry_grp).cumcount()
    has_entry = entry_grp > 0

    time_exit = bars_since_entry >= hold_bars
    recover_exit = close >= ref_at_entry
    stop_exit = (close - entry_price) <= -(stop_atr * atr_at_entry)

    exits = has_entry & (time_exit | recover_exit | stop_exit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits