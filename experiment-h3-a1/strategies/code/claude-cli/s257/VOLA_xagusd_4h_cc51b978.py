import pandas as pd
import numpy as np

# Constantes internas no ajustables: ATR de Wilder estándar (14 barras) y
# límite de mantenimiento en barras (60 barras de 4h ~ 10 sesiones), ninguna
# de las dos cambia la naturaleza de la señal, solo fijan una convención
# estándar de suavizado y un tope de seguridad temporal.
_ATR_PERIOD = 14
_HOLD_MAX = 60

PARAM_SPACE = {
    "lookback": (60, 300, "int"),
    "p_comp": (0.05, 0.35, "float"),
    "n_comp": (3, 20, "int"),
    "mult_vol": (1.2, 3.5, "float"),
    "p_exit": (0.5, 0.95, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rolling_percentile_rank(x):
    # Percentil causal del último valor de la ventana dentro de la propia
    # ventana: solo usa datos de la ventana trasera terminada en la barra
    # actual, sin mirar hacia adelante.
    last = x[-1]
    return float((x <= last).mean())


def indicators(df, lookback, p_comp, n_comp, mult_vol, p_exit):
    close = df["close"]
    volume = df["volume"]

    tr = _true_range(df)
    atr = tr.ewm(alpha=1.0 / _ATR_PERIOD, adjust=False, min_periods=_ATR_PERIOD).mean()

    atr_pctl = atr.rolling(lookback, min_periods=lookback).apply(
        _rolling_percentile_rank, raw=True
    )

    is_compressed = atr_pctl < p_comp
    # Compresión sostenida: se cumple en cada una de las últimas n_comp barras.
    sustained_compression = (
        is_compressed.rolling(n_comp, min_periods=n_comp).sum() == n_comp
    )

    # Media de volumen de las n_comp barras PREVIAS (excluye la barra actual).
    vol_prev_mean = volume.shift(1).rolling(n_comp, min_periods=n_comp).mean()
    volume_reactivation = volume > (mult_vol * vol_prev_mean)

    ind = pd.DataFrame(index=df.index)
    ind["atr"] = atr
    ind["atr_percentile"] = atr_pctl
    ind["is_compressed"] = is_compressed.astype(float)
    ind["sustained_compression"] = sustained_compression.astype(float)
    ind["volume_prev_mean"] = vol_prev_mean
    ind["volume_reactivation"] = volume_reactivation.astype(float)
    ind["p_comp_threshold"] = p_comp
    ind["p_exit_threshold"] = p_exit
    return ind


def generate_signals(df, lookback, p_comp, n_comp, mult_vol, p_exit):
    ind = indicators(df, lookback, p_comp, n_comp, mult_vol, p_exit)

    atr_pctl = ind["atr_percentile"]
    sustained_compression = ind["sustained_compression"] > 0
    volume_reactivation = ind["volume_reactivation"] > 0

    entries = (sustained_compression & volume_reactivation).fillna(False)

    # Barras transcurridas desde la última entrada (0 en la propia barra de
    # entrada), usado únicamente para el límite de mantenimiento hold_max.
    entry_groups = entries.cumsum()
    bars_since_entry = entry_groups.groupby(entry_groups).cumcount()
    hold_exit = bars_since_entry >= _HOLD_MAX

    expansion_exit = (atr_pctl > p_exit).fillna(False)

    exits = (expansion_exit | hold_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits