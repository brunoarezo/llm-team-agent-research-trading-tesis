import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (2, 10, "int"),
    "hold_bars": (4, 30, "int"),
    "filtro_ma": (20, 220, "int"),
    "vol_window": (20, 140, "int"),
}


def indicators(df, dia_entrada, hora_entrada, hold_bars, filtro_ma, vol_window):
    close = df["close"]

    ma = close.rolling(window=filtro_ma, min_periods=filtro_ma).mean()

    ret = close.pct_change()
    realized_vol = ret.rolling(window=vol_window, min_periods=vol_window).std()
    # mediana expandida histórica, sin mirar al futuro (shift(1) excluye la barra actual)
    expanding_median_vol = realized_vol.shift(1).expanding(min_periods=vol_window).median()

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # ventana previa al rollover diario (00:00 UTC asumido como corte): horas
    # dentro de [24 - hora_entrada, 24) del día de entrada.
    ventana_rollover = (hour >= (24 - hora_entrada)) & (hour < 24)
    dia_objetivo = (dow == dia_entrada)

    out = pd.DataFrame(index=idx)
    out["close"] = close
    out["ma"] = ma
    out["realized_vol"] = realized_vol
    out["expanding_median_vol"] = expanding_median_vol
    out["dia_objetivo"] = dia_objetivo.astype(float)
    out["ventana_rollover"] = ventana_rollover.astype(float)
    out["sobre_ma"] = (close > ma).astype(float)
    out["vol_baja"] = (realized_vol < expanding_median_vol).astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, hold_bars, filtro_ma, vol_window):
    ind = indicators(df, dia_entrada, hora_entrada, hold_bars, filtro_ma, vol_window)

    close = df["close"]
    ma = ind["ma"]
    realized_vol = ind["realized_vol"]
    expanding_median_vol = ind["expanding_median_vol"]

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    ventana_rollover = (hour >= (24 - hora_entrada)) & (hour < 24)
    dia_objetivo = (dow == dia_entrada)

    sobre_ma = close > ma
    vol_ok = realized_vol < expanding_median_vol
    # si la mediana expandida aún no tiene suficientes datos, no filtrar por vol
    vol_ok = vol_ok | expanding_median_vol.isna()

    valid = ma.notna() & realized_vol.notna()

    entries = dia_objetivo & ventana_rollover & sobre_ma & vol_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    exit_by_time = pd.Series(False, index=idx)
    exit_by_ma = close < ma

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_time_positions = entry_positions + hold_bars
    exit_time_positions = exit_time_positions[exit_time_positions < n]
    if len(exit_time_positions) > 0:
        exit_by_time.iloc[exit_time_positions] = True

    exits = (exit_by_time | exit_by_ma.fillna(False)) & valid
    exits = exits.fillna(False)

    return entries, exits