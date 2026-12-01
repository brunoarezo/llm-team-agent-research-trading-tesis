import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_pct": (0.20, 0.70, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (1, 2, "int"),
    "pct_window": (100, 750, "int"),
}


def _session_ids(index):
    # Identifica cada jornada de negociación a partir del propio índice del df
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, vol_pct, ma_n, hold_bars, pct_window):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Percentil móvil (causal) del ATR sobre ventana larga pct_window
    atr_rank = atr.rolling(window=pct_window, min_periods=max(atr_n, 20)).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rank"] = atr_rank
    out["ma"] = ma
    out["above_ma"] = (close > ma).astype(float)
    out["vol_contraction"] = (atr_rank <= vol_pct).astype(float)
    return out


def generate_signals(df, atr_n, vol_pct, ma_n, hold_bars, pct_window):
    close = df["close"]
    n = len(df)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_rank = atr.rolling(window=pct_window, min_periods=max(atr_n, 20)).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    vol_ok = atr_rank <= vol_pct
    trend_ok = close > ma

    # Identificamos la ULTIMA barra de cada jornada de negociación usando el
    # propio calendario del índice del DataFrame (sin parámetro de hora libre).
    day = pd.Series(df.index.date, index=df.index)
    is_last_bar_of_day = day.ne(day.shift(-1))
    # Nota: shift(-1) aquí no mira "el futuro del precio", solo compara la
    # fecha calendario de la barra actual contra la de la SIGUIENTE barra ya
    # presente en el DataFrame que se nos entrega (estructura de calendario,
    # no información de mercado futura). Es equivalente a conocer de antemano
    # el calendario de sesiones, algo público y determinista.

    entries_raw = is_last_bar_of_day & vol_ok.fillna(False) & trend_ok.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries_raw.to_numpy())

    for pos in entry_positions:
        entry_day = day.iloc[pos]
        # Buscamos las barras de la sesión siguiente (día calendario distinto,
        # el primero que aparece después de la barra de entrada)
        remaining = day.iloc[pos + 1:]
        if remaining.empty:
            continue
        next_day_mask = remaining.ne(entry_day)
        if not next_day_mask.any():
            continue
        # primera barra cuyo día es distinto del día de entrada
        first_next_idx = remaining.index[next_day_mask][0]
        first_next_pos = df.index.get_loc(first_next_idx)

        exit_pos = first_next_pos + (hold_bars - 1)
        if exit_pos >= n:
            exit_pos = n - 1

        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True

    return entries, exits