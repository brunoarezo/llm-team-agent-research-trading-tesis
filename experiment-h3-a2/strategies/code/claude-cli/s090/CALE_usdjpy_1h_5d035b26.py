import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hora_salida": (0, 23, "int"),
    "hold_bars": (12, 72, "int"),
    "umbral_retorno": (-0.005, 0.005, "float"),
}


def indicators(df, hora_entrada, hora_salida, hold_bars, umbral_retorno):
    idx = df.index
    dates = idx.normalize()

    # Retorno propio de cada día (open->close), calculado sólo con datos
    # de ese mismo día, sin cruzar hacia el día siguiente.
    daily_open = df['open'].groupby(dates).first()
    daily_close = df['close'].groupby(dates).last()
    daily_ret = (daily_close / daily_open) - 1.0

    # Se desplaza una posición (día de trading anterior) para que el valor
    # asignado a cada barra sea el retorno del día previo, ya cerrado y
    # por tanto conocido de antemano: nunca información futura.
    daily_ret_known = daily_ret.shift(1)
    prev_day_return = pd.Series(dates.map(daily_ret_known).values, index=idx)

    out = pd.DataFrame(index=idx)
    out['dow'] = idx.dayofweek.astype(float)          # lunes=0 ... domingo=6
    out['hour'] = idx.hour.astype(float)
    out['prev_trading_day_return'] = prev_day_return
    return out


def generate_signals(df, hora_entrada, hora_salida, hold_bars, umbral_retorno):
    ind = indicators(df, hora_entrada, hora_salida, hold_bars, umbral_retorno)
    dow = ind['dow'].values.astype(int)
    hour = ind['hour'].values.astype(int)
    prev_ret = ind['prev_trading_day_return'].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Entrada: barra cerrada del jueves a hora_entrada, después de que el
    # miércoles ya cerró, y sólo si el retorno del miércoles fue negativo
    # (la compra por rollover de swap no se sostuvo).
    is_thursday_entry_bar = (dow == 3) & (hour == hora_entrada)
    valid_signal = prev_ret < umbral_retorno  # NaN -> False automáticamente
    entry_mask = is_thursday_entry_bar & valid_signal
    entries.iloc[:] = entry_mask

    entry_positions = np.flatnonzero(entry_mask)
    for pos in entry_positions:
        max_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_pos  # por defecto: límite de hold_bars
        for j in range(pos + 1, max_pos + 1):
            if dow[j] == 4 and hour[j] == hora_salida:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits