import pandas as pd
import numpy as np

PARAM_SPACE = {
    "start_h": (12, 20, "int"),
    "disc": (0.003, 0.03, "float"),
    "exit_h": (4, 14, "int"),
    "stop_frac": (0.01, 0.08, "float"),
}


def _ref_viernes(df):
    # close de la última barra cerrada del viernes anterior, propagado hacia
    # adelante solo con información ya conocida (ffill, sin mirar al futuro).
    dow = df.index.dayofweek  # viernes = 4
    is_friday = dow == 4
    ref = pd.Series(np.where(is_friday, df["close"].values, np.nan), index=df.index)
    ref = ref.ffill()
    return ref


def indicators(df, start_h, disc, exit_h, stop_frac):
    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    hour = df.index.hour

    ref_viernes = _ref_viernes(df)

    # fracción de descuento respecto al cierre del viernes de referencia
    discount = df["close"] / ref_viernes - 1.0

    is_saturday_late = (dow == 5) & (hour >= start_h)
    is_sunday = dow == 6
    in_weekend_window = is_saturday_late | is_sunday

    is_monday_exit_hour = (dow == 0) & (hour >= exit_h)

    out = pd.DataFrame(
        {
            "ref_viernes": ref_viernes,
            "discount": discount,
            "in_weekend_window": in_weekend_window.astype(float),
            "is_monday_exit_hour": is_monday_exit_hour.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, start_h, disc, exit_h, stop_frac):
    ind = indicators(df, start_h, exit_h=exit_h, disc=disc, stop_frac=stop_frac)

    entries = (ind["in_weekend_window"] > 0) & (ind["discount"] <= -disc)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan

    entries_arr = entries.values
    monday_exit_arr = (ind["is_monday_exit_hour"] > 0).values
    close_arr = df["close"].values

    for i in range(n):
        if in_position:
            # corte de pérdida: desplazamiento mayor al típico -> no hay prima que cobrar
            if close_arr[i] < entry_price * (1.0 - stop_frac):
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                continue
            # salida normal: primera barra del lunes con hora >= exit_h
            if monday_exit_arr[i]:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                continue
        else:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]

    # una sola posición abierta a la vez: anular entradas mientras ya hay posición abierta
    entries_final = pd.Series(False, index=df.index)
    in_position = False
    entry_price = np.nan
    for i in range(n):
        if in_position:
            entries_final.iloc[i] = False
            if close_arr[i] < entry_price * (1.0 - stop_frac):
                in_position = False
                entry_price = np.nan
            elif monday_exit_arr[i]:
                in_position = False
                entry_price = np.nan
        else:
            if entries_arr[i]:
                entries_final.iloc[i] = True
                in_position = True
                entry_price = close_arr[i]

    return entries_final, exits