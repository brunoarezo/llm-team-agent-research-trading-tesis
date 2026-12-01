import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_pct_thresh": (0.05, 0.5, "float"),
    "atr_len": (5, 30, "int"),
    "vol_lookback": (50, 300, "int"),
    "atr_rank_max": (0.5, 1.0, "float"),
}


def indicators(df, close_pct_thresh, atr_len, vol_lookback, atr_rank_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Agrupación por día de calendario (solo estructura temporal, no precios)
    date = df.index.normalize()
    idx_series = df.index.to_series()
    last_idx_per_day = idx_series.groupby(date).transform("max")
    first_idx_per_day = idx_series.groupby(date).transform("min")
    is_last_bar_of_day = idx_series == last_idx_per_day
    is_first_bar_of_day = idx_series == first_idx_per_day

    # Rango del día construido SOLO con barras ya cerradas (acumulado causal)
    cum_high = high.groupby(date).cummax()
    cum_low = low.groupby(date).cummin()
    day_range = (cum_high - cum_low).replace(0, np.nan)
    close_pct_in_range = (close - cum_low) / day_range

    # Cierre del día anterior conocido de forma causal:
    # - last_close_series solo tiene valor en la última barra de cada día
    # - ffill propaga ese valor hacia adelante (solo usa pasado)
    # - shift(1) retrasa un paso para que, en la propia última barra del día D,
    #   todavía se vea el cierre de D-1 y no el de D (que recién se completa ahí)
    last_close_series = close.where(is_last_bar_of_day)
    day_close_ffill = last_close_series.ffill()
    prev_day_close = day_close_ffill.shift(1)
    day_return = close / prev_day_close - 1

    # ATR causal estándar
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_len, min_periods=atr_len).mean()

    # Percentil de volatilidad calculado en ventana móvil (rolling, no full-series):
    # en cada barra solo compara el ATR actual contra los ATR de la ventana pasada,
    # nunca contra valores futuros.
    min_periods_rank = max(10, vol_lookback // 5)

    def _causal_pct_rank(x):
        return (x <= x[-1]).mean()

    atr_rank = atr.rolling(vol_lookback, min_periods=min_periods_rank).apply(
        _causal_pct_rank, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["close_pct_in_range"] = close_pct_in_range
    out["day_return"] = day_return
    out["atr"] = atr
    out["atr_rank"] = atr_rank
    out["is_last_bar_of_day"] = is_last_bar_of_day.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, close_pct_thresh, atr_len, vol_lookback, atr_rank_max):
    ind = indicators(df, close_pct_thresh, atr_len, vol_lookback, atr_rank_max)

    entries = (
        (ind["is_last_bar_of_day"] > 0.5)
        & (ind["close_pct_in_range"] <= close_pct_thresh)
        & (ind["day_return"] < 0)
        & (ind["atr_rank"] <= atr_rank_max)
    ).fillna(False)

    # Salida una barra después de la entrada (la barra siguiente es la
    # primera de la sesión próxima, ya que el dataset solo contiene barras
    # de sesión regular). shift(1) usa el pasado, nunca el futuro.
    exits = entries.shift(1, fill_value=False)

    return entries, exits