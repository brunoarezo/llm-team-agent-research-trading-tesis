import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (1, 5, "int"),        # nº de días previos completos exigidos
    "ret_thr": (0.0, 3.0, "float"), # umbral (en %) para la suma de esos retornos
    "hold_bars": (1, 40, "int"),    # barras horarias que se mantiene la posición
}


def _prev_days_stats(df, n_down):
    """
    Calcula, para cada barra, estadísticos de los retornos diarios close-a-close
    de los n_down días CALENDARIO previos ya cerrados (sin usar el día en curso).
    Devuelve dos Series alineadas con df.index:
      - suma de esos n_down retornos (%)
      - máximo de esos n_down retornos (%)  (si es < 0 => todos son negativos)
    """
    day_key = df.index.normalize()

    # Cierre de cada día calendario (solo se "conoce" al terminar ese día).
    daily_close = df["close"].groupby(day_key).last()
    daily_close = daily_close.sort_index()

    # Retorno close-a-close de cada día (usa el cierre del día D y D-1).
    daily_ret = daily_close.pct_change() * 100.0

    # Suma y máximo de los últimos n_down retornos diarios, en el propio día D
    # (esto todavía incluye el retorno del día D, así que hay que desplazarlo).
    roll_sum = daily_ret.rolling(window=n_down, min_periods=n_down).sum()
    roll_max = daily_ret.rolling(window=n_down, min_periods=n_down).max()

    # Desplazamos 1 día calendario: el valor asociado al día D pasa a resumir
    # los retornos de los días D-1 ... D-n_down, todos ya cerrados ANTES de
    # que empiece el día D. Ningún dato del día D (ni posterior) interviene.
    prev_sum_daily = roll_sum.shift(1)
    prev_max_daily = roll_max.shift(1)

    prev_sum_map = prev_sum_daily.to_dict()
    prev_max_map = prev_max_daily.to_dict()

    prev_sum = pd.Series(day_key.map(prev_sum_map), index=df.index, dtype=float)
    prev_max = pd.Series(day_key.map(prev_max_map), index=df.index, dtype=float)

    return prev_sum, prev_max


def indicators(df, n_down, ret_thr, hold_bars):
    prev_sum, prev_max = _prev_days_stats(df, n_down)

    out = pd.DataFrame(index=df.index)
    out["prev_days_ret_sum_pct"] = prev_sum
    out["prev_days_ret_max_pct"] = prev_max
    return out


def generate_signals(df, n_down, ret_thr, hold_bars):
    ind = indicators(df, n_down, ret_thr, hold_bars)

    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)
    is_first_bar_of_day = day_key_series != day_key_series.shift(1)

    is_wednesday = df.index.dayofweek == 2

    all_negative = ind["prev_days_ret_max_pct"] < 0.0
    sum_below_thr = ind["prev_days_ret_sum_pct"] <= -ret_thr
    weak_condition = (all_negative | sum_below_thr).fillna(False)

    entries = pd.Series(is_wednesday, index=df.index) & is_first_bar_of_day & weak_condition
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits