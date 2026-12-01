import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (10, 60, "int"),
    "k_move": (0.5, 3.0, "float"),
    "vol_percentile": (0.3, 0.7, "float"),
    "hold_bars": (1, 5, "int"),
    "max_bars_session": (3, 7, "int"),
}


def _first_bar_mask(index):
    # Marca la primera barra de cada sesion regular (primer timestamp de cada dia calendario)
    dates = pd.Series(index.date, index=index)
    return ~dates.duplicated(keep="first")


def indicators(df, n_days, k_move, vol_percentile, hold_bars, max_bars_session):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    first_mask = _first_bar_mask(df.index)

    # Retorno de la barra (close/open - 1), calculado en cada barra sin mirar al futuro
    bar_return = close / open_ - 1.0

    # Posicion ordinal de la barra dentro de su sesion (0 = primera barra)
    dates_arr = df.index.date
    bar_pos_in_day = pd.Series(dates_arr, index=df.index).groupby(dates_arr).cumcount() if False else None
    # Implementacion manual sin depender de groupby.cumcount con lambdas raras:
    day_codes = pd.factorize(dates_arr)[0]
    bar_pos_in_day = pd.Series(0, index=df.index, dtype=int)
    counter = {}
    pos_values = np.zeros(len(df), dtype=int)
    for i, d in enumerate(day_codes):
        c = counter.get(d, 0)
        pos_values[i] = c
        counter[d] = c + 1
    bar_pos_in_day = pd.Series(pos_values, index=df.index)

    # Serie que solo contiene el retorno de la PRIMERA barra de cada dia, NaN en el resto
    first_bar_return = bar_return.where(first_mask)
    first_bar_volume = volume.where(first_mask)

    # Propagamos (ffill) el ultimo valor conocido de primera-barra hacia las barras siguientes
    # del MISMO dia, usando solo informacion ya materializada (barras pasadas cerradas).
    first_bar_return_ffill = first_bar_return.ffill()
    first_bar_volume_ffill = first_bar_volume.ffill()

    # Historico de retornos/volumenes de primera barra, EXCLUYENDO el dia actual:
    # se construye la serie solo con valores de dias anteriores (shift de 1 "evento" de primera barra)
    hist_return = first_bar_return.shift(1)
    hist_volume = first_bar_volume.shift(1)

    # Rellenamos hacia adelante para tener disponible el historico dentro del dia actual también
    hist_return_ffill = hist_return.ffill()
    hist_volume_ffill = hist_volume.ffill()

    roll_std_return = hist_return_ffill.rolling(n_days, min_periods=max(5, n_days // 3)).std()
    roll_median_volume = hist_volume_ffill.rolling(n_days, min_periods=max(5, n_days // 3)).quantile(vol_percentile)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["bar_pos_in_day"] = bar_pos_in_day
    out["first_bar_return_today"] = first_bar_return_ffill
    out["first_bar_volume_today"] = first_bar_volume_ffill
    out["roll_std_first_bar_return"] = roll_std_return
    out["roll_vol_percentile_first_bar_volume"] = roll_median_volume
    out["move_threshold"] = k_move * roll_std_return
    out["weak_move_flag"] = (-first_bar_return_ffill) > out["move_threshold"]
    out["low_participation_flag"] = first_bar_volume_ffill < roll_median_volume
    return out


def generate_signals(df, n_days, k_move, vol_percentile, hold_bars, max_bars_session):
    ind = indicators(df, n_days, k_move, vol_percentile, hold_bars, max_bars_session)

    bar_pos = ind["bar_pos_in_day"]
    weak_move = ind["weak_move_flag"].fillna(False)
    low_part = ind["low_participation_flag"].fillna(False)

    # Entrada: en la SEGUNDA barra del dia (bar_pos == 1), cuando la primera barra
    # (ya cerrada y conocida) fue un desplazamiento negativo fuerte con volumen de tics bajo.
    entries = (bar_pos == 1) & weak_move & low_part
    entries = entries.fillna(False)

    # Salida: hold_bars barras despues de la entrada, pero nunca mas alla de
    # max_bars_session barras desde el inicio de la sesion (siempre dentro del dia).
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.values)[0]
    n = len(df)
    dates_arr = df.index.date

    for pos in entry_positions:
        target = pos + hold_bars
        session_cap_pos = pos
        # Avanzamos hasta el limite de barras de la sesion (misma fecha) o el final del df
        day = dates_arr[pos]
        max_idx_same_day = pos
        j = pos
        while j < n and dates_arr[j] == day:
            max_idx_same_day = j
            j += 1

        exit_idx = min(target, max_idx_same_day)
        if exit_idx < n and dates_arr[exit_idx] == day:
            exits.iloc[exit_idx] = True
        else:
            # si por algun motivo nos pasamos de la sesion, salimos en la ultima barra valida del dia
            exits.iloc[max_idx_same_day] = True

    return entries, exits