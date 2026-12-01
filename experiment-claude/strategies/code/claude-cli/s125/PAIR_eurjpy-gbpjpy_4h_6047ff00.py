import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z_low": (0.5, 3.5, "float"),
    "entry_z_high": (0.5, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _bars_since(flag: pd.Series) -> pd.Series:
    """Barras transcurridas desde la última vez que `flag` fue True.
    Solo usa información pasada (ffill hacia adelante en el tiempo);
    NaN mientras `flag` nunca haya sido True todavía."""
    positions = pd.Series(np.arange(len(flag)), index=flag.index, dtype="float64")
    last_true_pos = positions.where(flag.fillna(False), np.nan).ffill()
    return positions - last_true_pos


def indicators(df_a, df_b, lookback, entry_z_low, entry_z_high, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    # Media y desviación calculadas SOLO con barras cerradas hasta la anterior
    # (shift(1) antes del rolling), para que el z-score del cierre actual
    # nunca use su propia realización dentro de la referencia estadística.
    spread_mean = log_spread.shift(1).rolling(lookback, min_periods=lookback).mean()
    spread_std = log_spread.shift(1).rolling(lookback, min_periods=lookback).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)

    zscore = (log_spread - spread_mean) / spread_std_safe

    raw_long_entry = (zscore < -entry_z_low).fillna(False)
    raw_short_entry = (zscore > entry_z_high).fillna(False)

    bars_since_long = _bars_since(raw_long_entry)
    bars_since_short = _bars_since(raw_short_entry)

    out = pd.DataFrame(index=log_spread.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["bars_since_long_entry"] = bars_since_long
    out["bars_since_short_entry"] = bars_since_short
    return out


def generate_signals(df_a, df_b, lookback, entry_z_low, entry_z_high, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z_low, entry_z_high, exit_z, hold_max)
    zscore = ind["zscore"]

    raw_long_entry = (zscore < -entry_z_low).fillna(False)
    raw_short_entry = (zscore > entry_z_high).fillna(False)

    # Aseguramos exclusividad entre las dos entradas (por construcción de
    # signo ya no se solapan, pero se refuerza explícitamente).
    entradas_largo = raw_long_entry & ~raw_short_entry
    entradas_corto = raw_short_entry & ~raw_long_entry

    bars_since_long = _bars_since(entradas_largo).fillna(np.inf)
    bars_since_short = _bars_since(entradas_corto).fillna(np.inf)

    # Régimen de posición inferido: cuál de las dos entradas fue la más
    # reciente. En caso de empate (no debería ocurrir salvo en la primera
    # barra) se prioriza el largo para evitar ambigüedad.
    in_long_regime = (bars_since_long <= bars_since_short) & np.isfinite(bars_since_long)
    in_short_regime = (bars_since_short < bars_since_long) & np.isfinite(bars_since_short)

    reversion_exit = (zscore.abs() < exit_z).fillna(False)
    hold_timeout_long = bars_since_long >= hold_max
    hold_timeout_short = bars_since_short >= hold_max

    raw_exit_long = in_long_regime & (reversion_exit | hold_timeout_long)
    raw_exit_short = in_short_regime & (reversion_exit | hold_timeout_short)

    # Ninguna salida puede coincidir con una entrada en la misma barra, y
    # por construcción de los regímenes, salida-largo y salida-corto tampoco
    # pueden coincidir entre sí.
    salidas_largo = raw_exit_long & ~entradas_largo & ~entradas_corto
    salidas_corto = raw_exit_short & ~entradas_largo & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto