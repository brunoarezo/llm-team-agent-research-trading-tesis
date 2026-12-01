import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_bars": (5, 30, "int"),
    "squeeze_pct": (10.0, 45.0, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "hold_bars": (3, 20, "int"),
    "lookback_pct": (100, 400, "int"),
}


def indicators(df, squeeze_bars, squeeze_pct, tick_mult, hold_bars, lookback_pct):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    squeeze_bars = int(squeeze_bars)
    hold_bars = int(hold_bars)
    lookback_pct = int(lookback_pct)

    # Rango de contracción sobre las últimas squeeze_bars barras (incluye la actual
    # solo a través de high/low ya cerrados; se compara contra el máximo/mínimo
    # de la ventana PREVIA, excluyendo la barra en curso, para evitar look-ahead).
    range_high = high.rolling(squeeze_bars).max()
    range_low = low.rolling(squeeze_bars).min()
    range_width = range_high - range_low

    # Referencia previa: el rango de contracción evaluado en la barra anterior
    # (para comparar el cierre actual contra un rango ya conocido antes de esta barra).
    prev_range_high = range_high.shift(1)
    prev_range_low = range_low.shift(1)
    prev_range_width = range_width.shift(1)

    # Percentil histórico del ancho de rango sobre las últimas lookback_pct barras,
    # calculado solo con datos pasados (rolling, sin centrar).
    pct_threshold = range_width.rolling(lookback_pct, min_periods=squeeze_bars).quantile(
        squeeze_pct / 100.0
    )
    prev_pct_threshold = pct_threshold.shift(1)

    is_squeeze = prev_range_width < prev_pct_threshold

    # Confirmación de volumen de tics: volumen actual vs media de las squeeze_bars
    # barras previas (excluyendo la actual).
    avg_volume_prev = volume.shift(1).rolling(squeeze_bars).mean()
    volume_ratio = volume / avg_volume_prev

    range_mid = (prev_range_high + prev_range_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["range_high_prev"] = prev_range_high
    out["range_low_prev"] = prev_range_low
    out["range_width_prev"] = prev_range_width
    out["pct_threshold_prev"] = prev_pct_threshold
    out["is_squeeze"] = is_squeeze.astype(float)
    out["volume_ratio"] = volume_ratio
    out["range_mid_prev"] = range_mid
    out["close"] = close
    return out


def generate_signals(df, squeeze_bars, squeeze_pct, tick_mult, hold_bars, lookback_pct):
    ind = indicators(df, squeeze_bars, squeeze_pct, tick_mult, hold_bars, lookback_pct)
    close = df["close"]

    breakout_up = close > ind["range_high_prev"]
    volume_confirm = ind["volume_ratio"] > tick_mult
    squeeze_ok = ind["is_squeeze"] > 0.5

    entries = squeeze_ok & breakout_up & volume_confirm
    entries = entries.fillna(False)

    hold_bars = int(hold_bars)
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    close_vals = close.to_numpy()
    mid_vals = ind["range_mid_prev"].to_numpy()

    for idx in entry_idx:
        broken_mid = mid_vals[idx]
        limit = min(idx + hold_bars, n - 1)
        exit_pos = limit  # por defecto: tope de barras
        for j in range(idx + 1, limit + 1):
            if not np.isnan(broken_mid) and close_vals[j] < broken_mid:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits