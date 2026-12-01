import pandas as pd
import numpy as np

PARAM_SPACE = {
    # Numero de barras de 2h antes del cierre de la sesion en las que se
    # busca la entrada (1 = penultima barra del dia, 2 = antepenultima, ...).
    "barras_antes_cierre": (1, 3, "int"),
    # Umbral de retorno logaritmico acumulado intradiario (en %) que define
    # una "sesion debil" hasta el cierre de la barra anterior a la entrada.
    "umbral_dia": (0.05, 1.5, "float"),
    # Numero maximo de barras que se mantiene la posicion tras la entrada
    # (se recorta automaticamente si el dia termina antes).
    "hold_bars": (1, 4, "int"),
}


def _session_frame(df):
    """Calendario de sesion: dia calendario, posicion de la barra dentro del
    dia y numero total de barras de ese dia. Esto es estructura de calendario
    (conocida de antemano por el horario del mercado), no informacion de
    precio futura."""
    dates = df.index.normalize()
    pos_in_day = df.groupby(dates).cumcount()
    bars_per_day = df.groupby(dates)["close"].transform("size")
    first_open = df.groupby(dates)["open"].transform("first")
    log_ret_from_open = np.log(df["close"] / first_open)
    # retorno acumulado del dia HASTA EL CIERRE DE LA BARRA ANTERIOR:
    # shift(1) dentro de cada dia -> solo usa barras ya cerradas.
    ret_acum_prev = log_ret_from_open.groupby(dates).shift(1)
    return pos_in_day, bars_per_day, ret_acum_prev


def indicators(df, barras_antes_cierre, umbral_dia, hold_bars):
    pos_in_day, bars_per_day, ret_acum_prev = _session_frame(df)

    target_pos = bars_per_day - 1 - barras_antes_cierre

    out = pd.DataFrame(index=df.index)
    out["dow"] = df.index.dayofweek.astype(float)
    out["pos_in_day"] = pos_in_day.astype(float)
    out["bars_per_day"] = bars_per_day.astype(float)
    out["target_pos"] = target_pos.astype(float)
    out["ret_acum_prev"] = ret_acum_prev
    out["umbral_dia_frac"] = umbral_dia / 100.0
    out["is_expiry_dow"] = out["dow"].isin([0, 2, 4])
    out["is_entry_pos"] = pos_in_day == target_pos
    out["weak_session"] = ret_acum_prev < -(umbral_dia / 100.0)
    return out


def generate_signals(df, barras_antes_cierre, umbral_dia, hold_bars):
    ind = indicators(df, barras_antes_cierre, umbral_dia, hold_bars)

    entries = (ind["is_expiry_dow"] & ind["is_entry_pos"] & ind["weak_session"]).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    pos_in_day = ind["pos_in_day"].to_numpy()
    bars_per_day = ind["bars_per_day"].to_numpy()
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        # barras que quedan hasta el final de la sesion (siempre >= 1 porque
        # is_entry_pos exige pos_in_day <= bars_per_day - 2)
        remaining_in_day = int(bars_per_day[i] - pos_in_day[i] - 1)
        hold = min(int(hold_bars), max(remaining_in_day, 1))
        exit_i = min(i + hold, n - 1)
        exits.iloc[exit_i] = True

    return entries, exits