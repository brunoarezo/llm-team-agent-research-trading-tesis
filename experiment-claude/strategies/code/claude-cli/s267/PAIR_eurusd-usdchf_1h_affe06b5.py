import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # lookback para la media/desviación del sintético log(eurusd)+log(usdchf)
    "z_entry": (1.0, 3.0, "float"),     # umbral de z-score para abrir el spread
    "z_exit": (0.1, 1.0, "float"),      # umbral de z-score para cerrar el spread
    "hold_max": (5, 100, "int"),        # barras máximas en posición antes de forzar el cierre
    "vol_min_pct": (0.0, 0.5, "float"), # percentil mínimo (histórico propio) de la desviación típica exigido para operar
}


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    return idx, close_a, close_b


def indicators(df_a, df_b, ventana, umbral_z=None, z_entry=None, z_exit=None, hold_max=None, vol_min_pct=None):
    # Nota: se aceptan nombres explícitos de PARAM_SPACE; umbral_z no se usa (placeholder de compatibilidad de firma).
    idx, close_a, close_b = _align(df_a, df_b)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    synthetic = log_a + log_b  # residuo ~ log(eurchf) salvo signo/constante

    ventana = int(ventana)
    mean = synthetic.rolling(window=ventana, min_periods=ventana).mean()
    std = synthetic.rolling(window=ventana, min_periods=ventana).std()

    zscore = (synthetic - mean) / std
    zscore = zscore.where(std > 0)

    # Percentil causal de la desviación típica dentro de su propia historia (solo usa datos hasta t, sin fuga futura).
    vol_rank = std.expanding(min_periods=1).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame({
        "synthetic": synthetic,
        "mean": mean,
        "std": std,
        "zscore": zscore,
        "vol_rank": vol_rank,
    }, index=idx)

    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_min_pct):
    idx, close_a, close_b = _align(df_a, df_b)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    synthetic = log_a + log_b

    ventana = int(ventana)
    hold_max = int(hold_max)

    mean = synthetic.rolling(window=ventana, min_periods=ventana).mean()
    std = synthetic.rolling(window=ventana, min_periods=ventana).std()

    valid = std.notna() & (std > 0)
    zscore = ((synthetic - mean) / std).where(valid)

    vol_rank = std.expanding(min_periods=1).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    vol_ok = valid & (vol_rank >= vol_min_pct)

    # Spread barato -> largo (largo eurusd, corto usdchf)
    raw_long_entry = valid & vol_ok & (zscore < -z_entry)
    # Spread caro -> corto (corto eurusd, largo usdchf)
    raw_short_entry = valid & vol_ok & (zscore > z_entry)

    # Salidas por reversión del z-score (no requieren el filtro de volatilidad)
    long_exit_z = valid & (zscore > -z_exit)
    short_exit_z = valid & (zscore < z_exit)

    n = len(idx)
    positions = np.arange(n)

    # Barras transcurridas desde la última entrada larga (solo usa información pasada: ffill hacia adelante)
    long_entry_idx = pd.Series(np.where(raw_long_entry.values, positions, np.nan), index=idx).ffill()
    bars_since_long = positions - long_entry_idx.values
    hold_exceeded_long = pd.Series(np.where(np.isnan(long_entry_idx.values), False, bars_since_long >= hold_max), index=idx)

    short_entry_idx = pd.Series(np.where(raw_short_entry.values, positions, np.nan), index=idx).ffill()
    bars_since_short = positions - short_entry_idx.values
    hold_exceeded_short = pd.Series(np.where(np.isnan(short_entry_idx.values), False, bars_since_short >= hold_max), index=idx)

    entradas_largo = raw_long_entry.fillna(False)
    entradas_corto = raw_short_entry.fillna(False)

    salidas_largo = (long_exit_z.fillna(False) | hold_exceeded_long).fillna(False)
    salidas_corto = (short_exit_z.fillna(False) | hold_exceeded_short).fillna(False)

    # Exclusividad estricta entre entrada larga y entrada corta (por construcción no pueden coincidir,
    # pero se fuerza explícitamente para robustez).
    both_entry = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~both_entry
    entradas_corto = entradas_corto & ~both_entry

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto