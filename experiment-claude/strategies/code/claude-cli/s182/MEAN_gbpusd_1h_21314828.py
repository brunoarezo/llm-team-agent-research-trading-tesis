import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),       # barras usadas para el rango medio verdadero (ATR) de referencia
    "g": (0.2, 3.0, "float"),      # umbral del hueco dominical, en múltiplos de ATR, para considerar el hueco "bajista"
    "hold_bars": (4, 120, "int"),  # nº máximo de barras de 1h que se mantiene la posición si el hueco no se cierra antes
}


def _week_key(index):
    iso = index.isocalendar()
    return iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)


def _raw_components(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    # ATR conocido al INICIO de la barra actual (excluye la barra en curso)
    atr_prev = atr.shift(1)

    week_key = _week_key(df.index)
    is_new_week = week_key.ne(week_key.shift(1))
    is_new_week.iloc[0] = False  # la primera fila del histórico no tiene viernes previo real

    friday_close_raw = pd.Series(np.nan, index=df.index)
    friday_close_raw.loc[is_new_week] = prev_close.loc[is_new_week]
    friday_close = friday_close_raw.ffill()

    gap_ratio_raw = pd.Series(np.nan, index=df.index)
    valid = is_new_week & atr_prev.notna() & prev_close.notna()
    gap_ratio_raw.loc[valid] = (open_.loc[valid] - prev_close.loc[valid]) / atr_prev.loc[valid]
    gap_ratio = gap_ratio_raw.ffill()

    return tr, atr, atr_prev, friday_close, gap_ratio, is_new_week


def indicators(df, n_atr, g, hold_bars):
    tr, atr, atr_prev, friday_close, gap_ratio, is_new_week = _raw_components(df, n_atr)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_ref"] = atr_prev
    out["friday_close"] = friday_close
    out["gap_ratio"] = gap_ratio
    out["is_new_week"] = is_new_week.astype(int)
    out["gap_threshold"] = -g
    return out


def generate_signals(df, n_atr, g, hold_bars):
    _, _, _, friday_close, gap_ratio, is_new_week = _raw_components(df, n_atr)

    # Entramos en la barra SIGUIENTE a la primera barra de la semana (que ya cerró),
    # si el hueco calculado en esa primera barra fue bajista respecto a -g.
    entry_bar = is_new_week.shift(1).fillna(False)
    bullish_gap_signal = gap_ratio < -g

    entries = (entry_bar & bullish_gap_signal).fillna(False).astype(bool)

    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.values, positions, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill().values
    bars_since_entry = positions - last_entry_pos  # NaN mientras no ha habido ninguna entrada

    has_open_ref = ~np.isnan(last_entry_pos)

    exit_by_time = has_open_ref & (bars_since_entry == hold_bars)
    exit_gap_closed = (
        has_open_ref
        & (bars_since_entry > 0)
        & (df["close"].values >= friday_close.values)
    )

    exits = pd.Series(exit_by_time | exit_gap_closed, index=df.index).fillna(False).astype(bool)

    return entries, exits