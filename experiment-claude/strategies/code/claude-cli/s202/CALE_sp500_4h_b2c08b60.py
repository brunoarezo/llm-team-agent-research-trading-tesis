import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_weeks": (20, 90, "int"),
    "panic_pct_threshold": (0.05, 0.30, "float"),
    "gap_down_extra_bars": (0, 4, "int"),
}


def _last_bar_of_week_mask(df):
    # Barra que cierra la semana: es viernes (dow==4) y la barra teórica
    # siguiente (index + un timeframe de 4h) ya no cae en viernes. Se usa
    # aritmética sobre el propio timestamp de la barra actual (calendario
    # fijo y conocido de antemano), no se mira la fila siguiente del
    # DataFrame ni ningún dato de precio futuro.
    idx = df.index
    dow = idx.dayofweek
    next_dow = (idx + pd.Timedelta(hours=4)).dayofweek
    mask = (dow == 4) & (next_dow != 4)
    return pd.Series(mask, index=idx)


def indicators(df, lookback_weeks, panic_pct_threshold, gap_down_extra_bars):
    close = df["close"]
    open_ = df["open"]

    is_last_bar_of_week = _last_bar_of_week_mask(df)

    # Hueco entre el cierre de la barra anterior y la apertura de la barra
    # actual (solo usa la propia barra y la anterior, ninguna futura).
    prev_close = close.shift(1)
    gap_return = open_ / prev_close - 1.0

    # Serie del cierre semanal (solo definida en las barras de cierre de
    # viernes), propagada hacia adelante con ffill (permitido, solo mira
    # hacia atrás) para poder calcular el retorno semanal en cada viernes.
    weekly_close_track = close.where(is_last_bar_of_week).ffill()
    prev_weekly_close = weekly_close_track.shift(1)
    weekly_return = close / prev_weekly_close - 1.0

    # Percentil (rango 0-1) del retorno semanal actual dentro de las
    # últimas `lookback_weeks` semanas, calculado de forma causal sobre la
    # sub-serie compuesta únicamente por barras de cierre de viernes.
    weekly_return_only = weekly_return.where(is_last_bar_of_week)
    weekly_values = weekly_return_only.dropna()

    min_periods = max(10, lookback_weeks // 2)

    def _rank_last(x):
        last = x[-1]
        return float(np.sum(x <= last)) / len(x)

    pct_rank_weekly = weekly_values.rolling(
        lookback_weeks, min_periods=min_periods
    ).apply(_rank_last, raw=True)

    weekly_return_percentile = pct_rank_weekly.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["weekly_return"] = weekly_return
    out["weekly_return_percentile"] = weekly_return_percentile
    out["gap_return"] = gap_return
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(float)
    return out


def generate_signals(df, lookback_weeks, panic_pct_threshold, gap_down_extra_bars):
    ind = indicators(df, lookback_weeks, panic_pct_threshold, gap_down_extra_bars)

    is_last_bar_of_week = ind["is_last_bar_of_week"] > 0.5
    weekly_return_percentile = ind["weekly_return_percentile"]
    gap_return = ind["gap_return"]

    # Entrada: cierre de la última barra de 4h del viernes, salvo que el
    # retorno de esa semana esté en el decil (u otro percentil, parametrizable)
    # más negativo de las últimas `lookback_weeks` semanas.
    entries = (
        is_last_bar_of_week
        & weekly_return_percentile.notna()
        & (weekly_return_percentile >= panic_pct_threshold)
    )

    n = len(df)
    pos = np.arange(n)
    entry_positions = pos[entries.values]
    gap_vals = gap_return.values

    exits = pd.Series(False, index=df.index)

    for ep in entry_positions:
        # Salida base: la barra inmediatamente siguiente a la entrada
        # (primera barra de 4h tras el cierre del viernes, es decir, la
        # apertura del lunes).
        base_exit_pos = ep + 1
        if base_exit_pos >= n:
            continue

        gr = gap_vals[base_exit_pos]
        if not np.isnan(gr) and gr < 0:
            # Si el hueco del fin de semana fue negativo, se espera
            # `gap_down_extra_bars` barras adicionales antes de vender.
            exit_pos = min(base_exit_pos + gap_down_extra_bars, n - 1)
        else:
            exit_pos = base_exit_pos

        exits.iloc[exit_pos] = True

    return entries, exits