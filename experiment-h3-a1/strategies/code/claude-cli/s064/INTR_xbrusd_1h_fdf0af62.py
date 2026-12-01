import pandas as pd
import numpy as np

# Hora fija (UTC) de apertura de la sesión europea. No es un parámetro libre:
# solo define el punto de referencia frente al que se mide el desplazamiento.
HORA_APERTURA_EU = 7

PARAM_SPACE = {
    "hora_corte": (9, 20, "int"),     # hora UTC de cierre/evaluación de la ventana europea
    "n_atr": (5, 30, "int"),          # periodo del ATR usado para normalizar el desplazamiento
    "k_umbral": (0.3, 3.0, "float"),  # umbral de desplazamiento relativo al ATR
    "n_ma": (10, 100, "int"),         # media móvil de filtro de tendencia
    "hold_bars": (3, 20, "int"),      # barras horarias hasta el cierre americano
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_corte, n_atr, k_umbral, n_ma, hold_bars):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    ma = close.rolling(n_ma, min_periods=n_ma).mean()

    dates = df.index.normalize()
    hours = df.index.hour

    # Close de la barra de apertura europea, propagado hacia adelante dentro
    # de cada día (ffill solo usa valores pasados, nunca futuros).
    is_open_bar = pd.Series(hours == HORA_APERTURA_EU, index=df.index)
    open_eu = close.where(is_open_bar).groupby(dates).transform(lambda s: s.ffill())

    atr_safe = atr.where(atr > 0)
    d = (close - open_eu) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["open_eu"] = open_eu
    out["d"] = d
    return out


def generate_signals(df, hora_corte, n_atr, k_umbral, n_ma, hold_bars):
    ind = indicators(df, hora_corte, n_atr, k_umbral, n_ma, hold_bars)
    close = df["close"]
    hours = df.index.hour

    d = ind["d"]
    ma = ind["ma"]
    open_eu = ind["open_eu"]

    entry_signal_bar = (
        (hours == hora_corte)
        & d.notna()
        & ma.notna()
        & (d < -k_umbral)
        & (close > ma)
    )

    close_vals = close.to_numpy()
    open_eu_vals = open_eu.to_numpy()
    entry_signal_vals = entry_signal_bar.to_numpy()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    bars_since_entry = 0
    ref_open = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            recovered = (not np.isnan(ref_open)) and (close_vals[i] - ref_open) >= 0
            if recovered or bars_since_entry >= hold_bars:
                exits_list[i] = True
                in_position = False
                bars_since_entry = 0
                ref_open = np.nan
                continue

        if (not in_position) and entry_signal_vals[i] and not np.isnan(open_eu_vals[i]):
            entries_list[i] = True
            in_position = True
            bars_since_entry = 0
            ref_open = open_eu_vals[i]

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)

    return entries, exits