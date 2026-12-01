import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_cierre": (2, 12, "int"),
    "umbral_debilidad": (0.3, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, n_barras_cierre, umbral_debilidad, vol_n, hold_bars):
    close = df["close"]

    # Retorno de 4h, solo con datos ya cerrados
    ret_4h = close.pct_change()

    # Volatilidad de retornos de 4h medida sobre vol_n barras cerradas,
    # desplazada una barra para no usar el retorno de la barra actual
    vol_4h = ret_4h.rolling(window=vol_n, min_periods=vol_n).std()
    vol_4h_causal = vol_4h.shift(1)

    # Retorno de las ultimas n_barras_cierre barras de 4h, ambas ya cerradas
    # respecto a la barra actual (usa solo close[t-1] y close[t-1-n])
    ret_prev_n = close.shift(1) / close.shift(1 + n_barras_cierre) - 1

    # Debilidad expresada en multiplos de la desviacion tipica
    weakness_score = ret_prev_n / vol_4h_causal.replace(0.0, np.nan)

    # Deteccion de la barra de reapertura semanal: salto temporal grande
    # respecto a la barra anterior (hueco de fin de semana en FX)
    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    is_week_reopen = (time_diff_hours > 8.0).astype(float)
    is_week_reopen.iloc[0] = 0.0

    out = pd.DataFrame(index=df.index)
    out["ret_prev_n"] = ret_prev_n
    out["vol_4h_causal"] = vol_4h_causal
    out["weakness_score"] = weakness_score
    out["is_week_reopen"] = is_week_reopen
    out["umbral_debilidad_neg"] = -umbral_debilidad
    return out


def generate_signals(df, n_barras_cierre, umbral_debilidad, vol_n, hold_bars):
    ind = indicators(df, n_barras_cierre, umbral_debilidad, vol_n, hold_bars)

    is_week_reopen = ind["is_week_reopen"] > 0.5
    weak_condition = ind["weakness_score"] <= -umbral_debilidad

    entries = (is_week_reopen & weak_condition).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_idx = entry_idx + hold_bars
    exit_idx = exit_idx[exit_idx < n]
    exits.iloc[exit_idx] = True

    return entries, exits