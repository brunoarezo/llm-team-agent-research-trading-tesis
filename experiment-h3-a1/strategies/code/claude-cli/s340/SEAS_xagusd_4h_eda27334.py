import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "hold_bars": (1, 18, "int"),
    "umbral_viernes": (-2.0, 0.0, "float"),
}


def indicators(df, hora_entrada, hold_bars, umbral_viernes):
    close = df["close"]

    dow = df.index.dayofweek  # lunes=0 ... viernes=4, sabado=5, domingo=6
    hour = df.index.hour

    bar_ret = close.pct_change() * 100.0

    # Retorno acumulado intradía del viernes en curso (usando solo barras ya
    # cerradas de ese mismo día, sin mirar al futuro).
    is_friday = pd.Series(dow == 4, index=df.index)
    friday_group = (is_friday != is_friday.shift(1)).cumsum()
    friday_cum_ret = bar_ret.where(is_friday, 0.0).groupby(friday_group).cumsum()
    friday_cum_ret = friday_cum_ret.where(is_friday, np.nan)

    # Último valor conocido del retorno acumulado del viernes anterior,
    # propagado hacia adelante (ffill), nunca hacia atrás.
    last_friday_ret = friday_cum_ret.ffill()

    # Marca la primera barra de 4h del lunes en/posterior a hora_entrada UTC.
    is_monday = pd.Series(dow == 0, index=df.index)
    monday_group = (is_monday != is_monday.shift(1)).cumsum()
    eligible_monday_bar = is_monday & (hour >= hora_entrada)
    is_first_monday_entry_bar = eligible_monday_bar & (
        eligible_monday_bar.groupby(monday_group).cumsum() == 1
    )

    out = pd.DataFrame(index=df.index)
    out["bar_ret_pct"] = bar_ret
    out["last_friday_cum_ret_pct"] = last_friday_ret
    out["is_first_monday_entry_bar"] = is_first_monday_entry_bar.astype(float)
    out["friday_concession"] = (last_friday_ret < umbral_viernes).astype(float)

    return out


def generate_signals(df, hora_entrada, hold_bars, umbral_viernes):
    ind = indicators(df, hora_entrada, hold_bars, umbral_viernes)

    entries = (ind["is_first_monday_entry_bar"] > 0) & (ind["friday_concession"] > 0)
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for i in entry_idx:
        exit_pos = i + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits