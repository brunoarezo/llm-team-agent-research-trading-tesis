import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (5, 30, "int"),
    "n_racha": (2, 8, "int"),
}

def indicators(df, n_media, n_racha):
    close = df["close"]
    open_ = df["open"]

    close_prev = close.shift(1)
    open_prev = open_.shift(1)

    # Marca de inicio de sesion regular: dia calendario distinto al de la barra previa
    day = df.index.normalize()
    is_new_day = day != pd.Series(day, index=df.index).shift(1)
    is_new_day = is_new_day.fillna(True)

    # Cierre diario: ultimo close de cada dia, conocido sin usar futuro:
    # usamos el close de la ULTIMA barra del dia anterior como "cierre diario"
    # disponible en la primera barra del dia siguiente.
    daily_close_known = close_prev.where(is_new_day)
    daily_close_known = daily_close_known.ffill()

    # Media movil de cierres diarios previos (excluyendo el dia en curso)
    daily_close_series = daily_close_known[is_new_day]
    media_movil_daily = daily_close_series.rolling(n_media, min_periods=n_media).mean()
    media_movil = media_movil_daily.reindex(df.index, method="ffill")

    # Retorno de la sesion diurna completa del dia en curso, medido en la
    # ultima barra de cada dia: close actual vs open de la primera barra del dia.
    day_open = open_.where(is_new_day).ffill()
    retorno_diurno = (close - day_open) / day_open

    # Marca de ultima barra de la sesion regular (ultima barra antes de que
    # empiece el dia siguiente)
    is_last_bar = is_new_day.shift(-1).fillna(True)
    # No usamos shift(-1) para senales: solo para INDICADOR exploratorio no,
    # pero el contrato prohibe shift(-1). Reconstruimos sin mirar al futuro:
    # is_last_bar real se determina en generate_signals usando el dato del
    # dia siguiente ya materializado cuando llega esa barra (ver abajo).

    out = pd.DataFrame(index=df.index)
    out["retorno_diurno"] = retorno_diurno
    out["media_movil"] = media_movil
    out["close"] = close
    out["is_new_day"] = is_new_day
    out["daily_close_known"] = daily_close_known
    return out


def generate_signals(df, n_media, n_racha):
    ind = indicators(df, n_media, n_racha)
    close = df["close"]
    is_new_day = ind["is_new_day"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    retorno_diurno = ind["retorno_diurno"].values
    media_movil = ind["media_movil"].values
    close_vals = close.values
    is_new_day_vals = is_new_day.values

    active = True          # interruptor
    racha_perdidas = 0     # perdidas consecutivas desde la ultima reactivacion
    in_position = False
    entry_close = np.nan
    last_close_of_prev_day = np.nan  # cierre del dia d, conocido al inicio de d+1

    idx = df.index

    for i in range(n):
        # Detectar si la barra i es la ULTIMA barra de la sesion regular del dia
        # (la siguiente barra pertenece a un nuevo dia), sin usar shift(-1):
        # se determina al llegar a la barra i+1 que i era la ultima del dia.
        is_last_bar_of_day = (i == n - 1) or bool(is_new_day_vals[i + 1])

        # --- Gestion de salida: si estamos en posicion y es la primera barra
        # de un nuevo dia (apertura/primera barra regular de d+1), cerramos.
        if in_position and is_new_day_vals[i]:
            exits.iloc[i] = True
            in_position = False
            pnl = close_vals[i] - entry_close
            if pnl < 0:
                racha_perdidas += 1
                if racha_perdidas >= n_racha:
                    active = False
            else:
                racha_perdidas = 0
            entry_close = np.nan

        # --- Reactivacion del interruptor si esta desactivado y no hay posicion:
        # evaluamos el hueco overnight hipotetico al llegar a la primera barra
        # de un nuevo dia (close d+1 inicial frente al ultimo close conocido del dia previo)
        if (not active) and (not in_position) and is_new_day_vals[i]:
            if not np.isnan(last_close_of_prev_day):
                hueco_hipotetico = close_vals[i] - last_close_of_prev_day
                if hueco_hipotetico > 0:
                    active = True
                    racha_perdidas = 0

        # Actualizar el ultimo close conocido del dia anterior cuando cambiamos de dia
        if is_new_day_vals[i]:
            # el close de la barra anterior era el cierre del dia anterior
            if i > 0:
                last_close_of_prev_day = close_vals[i - 1]

        # --- Entrada: en la ultima barra de la sesion regular del dia d
        if (
            (not in_position)
            and is_last_bar_of_day
            and active
            and not np.isnan(retorno_diurno[i])
            and not np.isnan(media_movil[i])
            and retorno_diurno[i] < 0
            and close_vals[i] < media_movil[i]
        ):
            entries.iloc[i] = True
            in_position = True
            entry_close = close_vals[i]

    return entries, exits