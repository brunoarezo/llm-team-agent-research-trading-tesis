import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.001, 0.01, "float"),
    "hora_entrada": (6, 10, "int"),
    "hora_salida": (20, 23, "int"),
    "hold_bars": (24, 48, "int"),
}


def indicators(df, umbral_ret, hora_entrada, hora_salida, hold_bars):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    close = df["close"]

    # Cierre del viernes anterior (último cierre disponible con dow==4,
    # sin usar información futura: propagamos hacia adelante el último valor visto)
    is_friday = dow == 4
    friday_close = close.where(is_friday).ffill()
    friday_close_prev = friday_close.shift(1)  # el viernes ya cerrado antes de la semana actual

    # Cierre del martes (última barra cerrada del martes, propagado hacia adelante)
    is_tuesday = dow == 1
    tuesday_close = close.where(is_tuesday).ffill()

    # Retorno acumulado desde el cierre del viernes previo hasta el cierre del martes
    ret_lunes_martes = (tuesday_close - friday_close_prev) / friday_close_prev

    out = pd.DataFrame(index=idx)
    out["ret_lunes_martes"] = ret_lunes_martes
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, umbral_ret, hora_entrada, hora_salida, hold_bars):
    ind = indicators(df, umbral_ret, hora_entrada, hora_salida, hold_bars)
    idx = df.index
    dow = ind["dow"]
    hour = ind["hour"]
    ret_lunes_martes = ind["ret_lunes_martes"]

    n = len(idx)
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_wednesday = dow == 2
    is_entry_hour = hour == hora_entrada
    dollar_fuerte = ret_lunes_martes < -umbral_ret

    entry_mask = is_wednesday & is_entry_hour & dollar_fuerte & ret_lunes_martes.notna()
    entries.loc[entry_mask] = True

    entry_positions = np.flatnonzero(entry_mask.to_numpy())

    is_thursday = dow == 3
    is_exit_hour = hour == hora_salida

    for pos in entry_positions:
        limite = min(pos + hold_bars, n - 1)
        ventana_ini = pos + 1
        ventana_fin = limite

        salida_encontrada = False
        if ventana_fin >= ventana_ini:
            for j in range(ventana_ini, ventana_fin + 1):
                if is_thursday.iloc[j] and is_exit_hour.iloc[j]:
                    exits.iloc[j] = True
                    salida_encontrada = True
                    break

        if not salida_encontrada:
            exits.iloc[limite] = True

    return entries, exits