import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 12, "int"),
    "drop_mult": (0.2, 2.5, "float"),
    "vol_n": (20, 200, "int"),
    "hold_bars": (6, 72, "int"),
}


def indicators(df, entry_hour, drop_mult, vol_n, hold_bars):
    close = df["close"]

    weekday = df.index.dayofweek  # Monday=0 ... Sunday=6
    hour = df.index.hour

    # Último cierre observado de viernes y de domingo, propagado solo hacia
    # adelante (ffill), nunca hacia atrás: en cada barra usa únicamente
    # información ya materializada hasta esa barra.
    friday_mask = pd.Series(np.where(weekday == 4, close.values, np.nan), index=df.index)
    sunday_mask = pd.Series(np.where(weekday == 6, close.values, np.nan), index=df.index)
    friday_close = friday_mask.ffill()
    sunday_close = sunday_mask.ffill()

    # Retorno del fin de semana: solo válido una vez que existen ambos
    # anclas pasadas (ffill garantiza que no se usa nada futuro).
    weekend_ret = sunday_close / friday_close - 1.0

    # Volatilidad por barra de retornos pasados, desplazada una barra para
    # no incluir el propio retorno de la barra de entrada.
    ret = close.pct_change()
    bar_vol = ret.rolling(vol_n, min_periods=vol_n).std().shift(1)

    drop_threshold = -drop_mult * bar_vol
    drop_condition = weekend_ret < drop_threshold

    is_monday_entry_bar = (weekday == 0) & (hour == entry_hour)
    is_sunday_entry_bar = (weekday == 6) & (hour == entry_hour)
    entry_window = is_monday_entry_bar | is_sunday_entry_bar

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = friday_close
    out["sunday_close"] = sunday_close
    out["weekend_ret"] = weekend_ret
    out["bar_vol"] = bar_vol
    out["drop_threshold"] = drop_threshold
    out["drop_condition"] = drop_condition.astype(float)
    out["entry_window"] = entry_window.astype(float)
    return out


def generate_signals(df, entry_hour, drop_mult, vol_n, hold_bars):
    ind = indicators(df, entry_hour, drop_mult, vol_n, hold_bars)
    close = df["close"]

    entries = (ind["entry_window"] > 0.5) & (ind["drop_condition"] > 0.5)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    friday_close = ind["friday_close"]
    n = len(df)
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        target_close = friday_close.iloc[pos]
        max_exit_pos = min(pos + hold_bars, n - 1)

        exit_pos = max_exit_pos  # por defecto: cierre temporal
        if not np.isnan(target_close):
            # Busca la primera barra posterior a la entrada (y hasta el
            # límite de tenencia) en la que el precio recupera el cierre
            # del viernes; solo mira hacia adelante desde la propia
            # entrada, algo normal para una condición de salida.
            window_close = close.iloc[pos + 1: max_exit_pos + 1]
            recovered = window_close[window_close >= target_close]
            if len(recovered) > 0:
                exit_pos = df.index.get_loc(recovered.index[0])

        exits.iloc[exit_pos] = True

    return entries, exits