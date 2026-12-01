import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_window": (40, 90, "int"),
    "pctl_low": (10.0, 40.0, "float"),
    "max_down": (1.0, 8.0, "float"),
    "tail_bars": (2, 8, "int"),
    "hold_max": (4, 30, "int"),
}


def _bars_per_week(df):
    # 2h timeframe, mercado opera ~5 dias/semana -> aprox 60 barras/semana
    return 60


def indicators(df, week_window, pctl_low, max_down, tail_bars, hold_max):
    close = df["close"]
    bpw = _bars_per_week(df)

    # Media movil de la ventana semanal (usada como objetivo de salida)
    sma_week = close.rolling(window=week_window, min_periods=week_window).mean()

    # Percentil bajo del rango de cierres de la ventana (rolling, sin mirar al futuro)
    roll_pctl_low = close.rolling(window=week_window, min_periods=week_window).quantile(
        pctl_low / 100.0
    )

    # Retorno de la semana completa ANTERIOR ya materializada:
    # comparamos el cierre de hace bpw barras con el cierre de hace 2*bpw barras,
    # es decir una ventana de bpw barras totalmente cerrada antes del tramo actual.
    close_shift_bpw = close.shift(bpw)
    close_shift_2bpw = close.shift(2 * bpw)
    prev_week_return = (close_shift_bpw - close_shift_2bpw) / close_shift_2bpw * 100.0

    # Posicion dentro del ciclo semanal (0..bpw-1) usando el indice de barra,
    # asumiendo barras equiespaciadas y continuas de lunes a viernes.
    bar_pos_in_week = pd.Series(np.arange(len(df)) % bpw, index=df.index)

    # Indicador continuo: distancia del cierre al percentil bajo (negativo = por debajo)
    dist_to_low = close - roll_pctl_low

    out = pd.DataFrame(
        {
            "sma_week": sma_week,
            "roll_pctl_low": roll_pctl_low,
            "prev_week_return": prev_week_return,
            "bar_pos_in_week": bar_pos_in_week,
            "dist_to_low": dist_to_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, week_window, pctl_low, max_down, tail_bars, hold_max):
    close = df["close"]
    n = len(df)
    bpw = _bars_per_week(df)

    ind = indicators(df, week_window, pctl_low, max_down, tail_bars, hold_max)
    sma_week = ind["sma_week"]
    roll_pctl_low = ind["roll_pctl_low"]
    prev_week_return = ind["prev_week_return"]
    bar_pos_in_week = ind["bar_pos_in_week"]

    # Estamos dentro del tramo final de la semana (ultimas tail_bars barras del ciclo)
    in_tail = bar_pos_in_week >= (bpw - tail_bars)

    # Cierre por debajo del percentil bajo del rango reciente
    below_pctl = close < roll_pctl_low

    # La semana anterior completa no cayo mas de max_down% (excluye tendencia bajista genuina)
    not_strong_downtrend = prev_week_return >= -max_down

    valid_data = roll_pctl_low.notna() & prev_week_return.notna() & sma_week.notna()

    entries = in_tail & below_pctl & not_strong_downtrend & valid_data
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma_week.to_numpy()

    in_position = False
    bars_in_pos = 0
    entry_pointer = 0
    exit_list = []

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            recovered = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exit_list.append(i)
                in_position = False
                bars_in_pos = 0
        if not in_position and entries.iloc[i]:
            in_position = True
            bars_in_pos = 0

    for idx in exit_list:
        exits.iloc[idx] = True

    return entries, exits