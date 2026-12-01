import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (13, 21, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, hora_entrada, umbral_debilidad, hold_bars):
    idx = df.index
    is_friday = idx.weekday == 4

    # Primer open de cada viernes (usando solo información del propio día, sin mirar al futuro)
    day_key = idx.normalize()
    first_open_of_day = df.groupby(day_key)["open"].transform("first")

    # Retorno acumulado desde el primer open del día hasta el close de la barra actual (ya cerrada)
    cum_return_from_open = (df["close"] / first_open_of_day) - 1.0

    # Solo tiene sentido como "debilidad del viernes" en barras de viernes
    friday_cum_return = cum_return_from_open.where(is_friday)

    hour = idx.hour
    out = pd.DataFrame(index=idx)
    out["is_friday"] = is_friday.astype(float)
    out["hour"] = hour.astype(float)
    out["cum_return_from_open"] = cum_return_from_open
    out["friday_cum_return"] = friday_cum_return
    out["is_entry_hour"] = (hour == hora_entrada).astype(float)
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, hold_bars):
    idx = df.index
    is_friday = idx.weekday == 4
    hour = idx.hour

    day_key = idx.normalize()
    first_open_of_day = df.groupby(day_key)["open"].transform("first")
    cum_return_from_open = (df["close"] / first_open_of_day) - 1.0

    entries = (
        is_friday
        & (hour == hora_entrada)
        & (cum_return_from_open < -umbral_debilidad / 100.0)
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_day = day_key[pos]
        limit_pos = min(pos + hold_bars, n - 1)

        exit_pos = None
        # Buscar la primera barra cuyo día sea posterior al día de entrada (siguiente día hábil)
        for j in range(pos + 1, limit_pos + 1):
            if day_key[j] != entry_day:
                exit_pos = j
                break

        if exit_pos is None:
            # No se encontró cambio de día dentro de hold_bars: salir en el límite de barras
            exit_pos = limit_pos

        exits.iloc[exit_pos] = True

    return entries, exits