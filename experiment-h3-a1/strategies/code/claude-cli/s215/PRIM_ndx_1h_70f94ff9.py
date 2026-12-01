import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_min": (0.5, 0.95, "float"),
    "rango_max": (1.0, 4.0, "float"),
    "n_ref": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, pos_min, rango_max, n_ref, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Sesión de contado = día calendario del índice de la barra (sin usar info futura).
    session_date = df.index.normalize()

    # Máximo/mínimo del día ACUMULADOS hasta la barra actual (causal: solo pasado+presente).
    day_high_run = high.groupby(session_date).cummax()
    day_low_run = low.groupby(session_date).cummin()
    day_range_run = (day_high_run - day_low_run).replace(0.0, np.nan)

    # Posición del cierre dentro del rango del día, evaluado barra a barra (causal).
    pos = (close - day_low_run) / day_range_run

    # Rango del día (hasta ahora) relativo al precio.
    range_ratio = day_range_run / close

    # Última barra completa de la sesión de contado (cierre ~16:00 ET -> barra horaria 15:00-16:00).
    is_session_close = pd.Series(df.index.hour == 15, index=df.index)

    # Serie de una observación por sesión (el ratio final del día, solo en la barra de cierre).
    daily_ratio = range_ratio[is_session_close]
    min_periods = max(3, n_ref // 2)
    # Mediana de los n_ref días PREVIOS: shift(1) sobre la serie reducida (una fila por sesión)
    # excluye el propio día de la referencia -> solo pasado, nunca futuro.
    ref_median_daily = daily_ratio.rolling(window=n_ref, min_periods=min_periods).median().shift(1)

    range_ratio_ref = pd.Series(np.nan, index=df.index)
    range_ratio_ref.loc[ref_median_daily.index] = ref_median_daily.values

    range_ratio_cap = rango_max * range_ratio_ref
    pos_margin = pos - pos_min

    out = pd.DataFrame(
        {
            "day_close_pos": pos,
            "range_ratio": range_ratio,
            "range_ratio_ref_median": range_ratio_ref,
            "range_ratio_cap": range_ratio_cap,
            "pos_margin": pos_margin,
            "is_session_close": is_session_close.astype(float),
        },
        index=df.index,
    )

    return out


def generate_signals(df, pos_min, rango_max, n_ref, hold_bars):
    ind = indicators(df, pos_min, rango_max, n_ref, hold_bars)

    is_close = ind["is_session_close"] > 0.5
    pos_ok = ind["day_close_pos"] > pos_min
    range_ok = ind["range_ratio"] <= ind["range_ratio_cap"]
    ref_valid = ind["range_ratio_ref_median"].notna()

    entries = (is_close & pos_ok & range_ok & ref_valid).fillna(False).astype(bool)

    # Salida hold_bars barras después de la apertura de la sesión siguiente:
    # 1 barra para pasar del cierre a la apertura del día siguiente + hold_bars barras más.
    # shift positivo = solo pasado, nunca información futura.
    shift_bars = int(hold_bars) + 1
    exits = entries.shift(shift_bars, fill_value=False).astype(bool)

    return entries, exits