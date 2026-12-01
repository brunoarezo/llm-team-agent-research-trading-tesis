import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_gap": (20, 120, "int"),
    "k_gap": (0.5, 3.0, "float"),
    "tol_pct": (0.0, 0.01, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_first_bar_mask(df):
    # Primera barra de cada sesión: cambia la fecha calendario respecto a la barra anterior.
    day = pd.Series(df.index.date, index=df.index)
    first_bar = day.ne(day.shift(1))
    if len(first_bar) > 0:
        first_bar.iloc[0] = True
    return first_bar, day


def indicators(df, ventana_gap, k_gap, tol_pct, hold_bars):
    idx = df.index
    first_bar, day = _session_first_bar_mask(df)

    # Cierre de la última barra de la sesión previa = cierre de la barra inmediatamente anterior
    # a la primera barra de la sesión actual.
    prev_session_close = df["close"].shift(1)

    # Hueco de apertura, definido solo en la primera barra de cada sesión.
    gap = (df["open"] / prev_session_close - 1.0).where(first_bar)

    # Desviación estándar del hueco calculada SOLO con huecos pasados (excluye el hueco actual).
    gap_only = gap[first_bar]
    min_p = max(5, ventana_gap // 4)
    gap_std_only = gap_only.rolling(window=ventana_gap, min_periods=min_p).std().shift(1)

    gap_std = pd.Series(np.nan, index=idx)
    gap_std.loc[gap_std_only.index] = gap_std_only.values

    # Desviación del mínimo de la primera barra respecto a su propia apertura.
    low_dev = (df["low"] / df["open"] - 1.0).where(first_bar)

    # Barra alcista (cierre > apertura) solo informativa en la primera barra.
    bullish_first = (df["close"] > df["open"]).where(first_bar)

    out = pd.DataFrame(
        {
            "gap": gap,
            "gap_std": gap_std,
            "prev_session_close": prev_session_close.where(first_bar),
            "low_dev": low_dev,
            "bullish_first": bullish_first.astype(float),
            "first_bar": first_bar.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, ventana_gap, k_gap, tol_pct, hold_bars):
    ind = indicators(df, ventana_gap, k_gap, tol_pct, hold_bars)

    idx = df.index
    n = len(df)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    _, day_series = _session_first_bar_mask(df)
    day = day_series.values
    first_bar = ind["first_bar"].values.astype(bool)
    gap = ind["gap"].values
    gap_std = ind["gap_std"].values
    target_arr = ind["prev_session_close"].values
    low_dev = ind["low_dev"].values
    opens = df["open"].values
    closes = df["close"].values

    in_position = False
    entry_i = -1
    target = np.nan
    entry_day = None

    for i in range(n):
        # 1) Cierre forzoso: si comenzó una nueva sesión y seguíamos en posición
        #    (la sesión anterior ya terminó), cerramos de forma causal en la
        #    primera barra observada de la nueva sesión.
        if in_position and day[i] != entry_day:
            exits.iloc[i] = True
            in_position = False

        # 2) Salidas dentro de la misma sesión: objetivo alcanzado o barras cumplidas.
        if in_position:
            hit_target = (not np.isnan(target)) and (closes[i] >= target)
            hold_done = (i - entry_i) >= hold_bars
            if hit_target or hold_done:
                exits.iloc[i] = True
                in_position = False

        # 3) Evaluación de entrada (solo si no estamos en posición y es la
        #    primera barra de la sesión).
        if (not in_position) and first_bar[i]:
            g = gap[i]
            gs = gap_std[i]
            if not np.isnan(g) and not np.isnan(gs) and gs > 0:
                cond_gap_down = (g < 0.0) and (abs(g) > k_gap * gs)
                cond_no_extension = (not np.isnan(low_dev[i])) and (low_dev[i] >= -tol_pct)
                cond_bullish = closes[i] > opens[i]
                if cond_gap_down and cond_no_extension and cond_bullish:
                    entries.iloc[i] = True
                    in_position = True
                    entry_i = i
                    entry_day = day[i]
                    target = target_arr[i]

    # Cierre forzoso al final de los datos si quedó una posición abierta.
    if in_position and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits