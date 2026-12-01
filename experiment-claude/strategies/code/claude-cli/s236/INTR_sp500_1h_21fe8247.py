import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 16, "int"),
    "sma_n": (5, 30, "int"),
    "hold_bars": (1, 6, "int"),
    "incluir_martes": (0, 1, "int"),
}


def _daily_regime_filter(df, sma_n):
    """Cierre diario > SMA(sma_n) diaria, calculado solo con sesiones ya
    cerradas (sin usar la barra intradía en curso ni el día actual)."""
    daily_close = df["close"].resample("1D").last().dropna()
    daily_sma = daily_close.rolling(sma_n, min_periods=sma_n).mean()
    regime_daily = (daily_close > daily_sma).astype(float)

    # Desplazamos un día: el filtro de un día D se basa en el cierre y la
    # SMA calculados con el día anterior completo (D-1), nunca con D mismo.
    regime_daily_prev = regime_daily.shift(1)

    # Mapeamos el valor diario (referido al día anterior) a cada barra
    # intradía de ese día usando reindex + ffill sobre el índice de fechas.
    regime_by_day = regime_daily_prev.reindex(df.index.normalize()).values
    return pd.Series(regime_by_day, index=df.index)


def indicators(df, hora_entrada, sma_n, hold_bars, incluir_martes):
    regime = _daily_regime_filter(df, sma_n)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    dias_objetivo = [0, 1] if incluir_martes == 1 else [0]
    dow_match = dow.isin(dias_objetivo).astype(float)
    hour_match = (hour == hora_entrada).astype(float)

    out = pd.DataFrame(index=df.index)
    out["regime_up"] = regime
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["dow_match"] = dow_match
    out["hour_match"] = hour_match
    out["signal_strength"] = regime.fillna(0.0) * dow_match * hour_match
    return out


def generate_signals(df, hora_entrada, sma_n, hold_bars, incluir_martes):
    ind = indicators(df, hora_entrada, sma_n, hold_bars, incluir_martes)

    entries = (ind["signal_strength"] > 0).fillna(False)
    entries = entries & ind["regime_up"].notna()

    entry_idx = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits