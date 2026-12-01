import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_ref": (10, 120, "int"),
    "b_hi": (-1.5, -0.05, "float"),
}


def indicators(df, w_ref, b_hi):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()
    close = df["close"]

    mask16 = hours == 16
    mask22 = hours == 22
    mask23 = hours == 23

    # Series indexadas por fecha (una observacion por dia) con el cierre de
    # la barra de hora 16 y de hora 22 de ESE MISMO dia. Ambas barras estan
    # ya cerradas antes de que llegue la barra de hora 23 de ese mismo dia.
    close16_by_date = pd.Series(close.values[mask16], index=dates[mask16])
    close22_by_date = pd.Series(close.values[mask22], index=dates[mask22])

    common_dates = close16_by_date.index.intersection(close22_by_date.index)
    common_dates = common_dates.sort_values()
    close16_by_date = close16_by_date.loc[common_dates]
    close22_by_date = close22_by_date.loc[common_dates]

    # R del dia d: usa solo close16(d) y close22(d), ambas ya cerradas
    # antes de la barra de hora 23 del mismo dia d.
    R_day = np.log(close22_by_date / close16_by_date)
    R_day = R_day.reindex(common_dates)

    # sigma del dia d: desviacion de R sobre los w_ref dias ANTERIORES a d.
    # rolling(...).std() en la posicion d usa R[d-w_ref+1 .. d]; el shift(1)
    # desplaza ese valor a la posicion d+1, de modo que el valor que queda
    # alineado con el dia d solo contiene informacion de dias < d.
    sigma_day = R_day.rolling(window=w_ref, min_periods=w_ref).std().shift(1)
    z_day = R_day / sigma_day

    # Se proyectan R, sigma y z UNICAMENTE sobre la barra de hora 23 de cada
    # dia (la barra de entrada). El resto de las barras quedan en NaN: no se
    # les asigna ningun valor que dependa de datos del dia que todavia no
    # cerro para esa barra.
    R_full = pd.Series(np.nan, index=idx)
    sigma_full = pd.Series(np.nan, index=idx)
    z_full = pd.Series(np.nan, index=idx)

    dates23 = dates[mask23]
    R_full.loc[mask23] = R_day.reindex(dates23).values
    sigma_full.loc[mask23] = sigma_day.reindex(dates23).values
    z_full.loc[mask23] = z_day.reindex(dates23).values

    out = pd.DataFrame({"R": R_full, "sigma": sigma_full, "z": z_full}, index=idx)
    return out


def generate_signals(df, w_ref, b_hi):
    ind = indicators(df, w_ref, b_hi)
    idx = df.index
    hours = idx.hour
    weekday = idx.weekday  # 0=lunes ... 4=viernes

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    mask23 = hours == 23
    mon_a_jue = weekday <= 3  # lunes(0) a jueves(3); viernes(4) excluido

    z = ind["z"]
    entry_cond = mask23 & mon_a_jue & z.notna() & (z <= b_hi)
    entries.loc[entry_cond] = True

    # Salida: primera barra de hora 16 posterior a la entrada; si no existe
    # por festivo, primera barra de hora 17 disponible actua de respaldo.
    # Como hora 16 ocurre siempre antes que hora 17 dentro del mismo dia
    # cuando ambas existen, marcar las dos no adelanta la salida real.
    exit_cond = (hours == 16) | (hours == 17)
    exits.loc[exit_cond] = True

    return entries, exits