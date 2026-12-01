import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (0.3, 3.0, "float"),
    "week_n": (4, 26, "int"),
    "hold_bars": (1, 12, "int"),
}


def _week_transition_flags(df):
    # Atributos propios de cada barra (día de la semana de su propio
    # timestamp): no usan datos de ninguna otra fila.
    dow = pd.Series(df.index.dayofweek, index=df.index)
    # shift(1) mira solo hacia atrás (la fila anterior, ya conocida).
    prev_dow = dow.shift(1)
    is_monday_open = (dow == 0) & (prev_dow != 0)
    is_tuesday_open = (dow == 1) & (prev_dow != 1)
    return dow, is_monday_open, is_tuesday_open


def indicators(df, ret_thr, week_n, hold_bars):
    close = df["close"]
    dow, is_monday_open, is_tuesday_open = _week_transition_flags(df)

    # Al no existir barras de sábado/domingo, la barra inmediatamente
    # anterior a la apertura del lunes es, por construcción, la última
    # barra del viernes. close.shift(1) solo usa el cierre ya ocurrido.
    prev_close = close.shift(1)
    fri_close_this_week = pd.Series(np.nan, index=df.index)
    fri_close_this_week.loc[is_monday_open] = prev_close.loc[is_monday_open]

    # Se mantiene el último valor conocido durante toda la semana.
    # ffill solo propaga hacia adelante información ya observada.
    fri_close_ffill = fri_close_this_week.ffill()

    # Valor que tenía la serie justo antes de actualizarse esta semana:
    # el cierre de viernes de la semana anterior (dato pasado).
    prev_week_fri_close = fri_close_ffill.shift(1)

    weekly_ret_at_open = pd.Series(np.nan, index=df.index)
    valid = is_monday_open & prev_week_fri_close.notna()
    weekly_ret_at_open.loc[valid] = (
        fri_close_this_week.loc[valid] / prev_week_fri_close.loc[valid] - 1.0
    )
    weekly_ret = weekly_ret_at_open.ffill()

    # Serie compacta con un valor por semana (una fila por apertura de
    # lunes) para construir la desviación típica histórica usando
    # exclusivamente retornos semanales ya cerrados y anteriores a la
    # semana evaluada (shift(1) antes del rolling excluye la semana actual).
    weekly_ret_compact = weekly_ret_at_open.loc[is_monday_open]
    std_compact = (
        weekly_ret_compact.shift(1)
        .rolling(window=week_n, min_periods=max(3, week_n // 2))
        .std()
    )

    weekly_ret_std_at_open = pd.Series(np.nan, index=df.index)
    weekly_ret_std_at_open.loc[std_compact.index] = std_compact
    weekly_ret_std = weekly_ret_std_at_open.ffill()

    weekly_z = weekly_ret / weekly_ret_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "weekly_ret": weekly_ret,
            "weekly_ret_std": weekly_ret_std,
            "weekly_z": weekly_z,
            "monday_open_flag": is_monday_open.astype(float),
            "tuesday_open_flag": is_tuesday_open.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_thr, week_n, hold_bars):
    ind = indicators(df, ret_thr, week_n, hold_bars)
    dow, is_monday_open, is_tuesday_open = _week_transition_flags(df)

    weak_week = ind["weekly_ret"] < 0
    strong_signal = ind["weekly_z"].abs() > ret_thr

    entries = (
        is_monday_open
        & weak_week.fillna(False)
        & strong_signal.fillna(False)
        & ind["weekly_z"].notna()
    )

    # Salida hold_bars barras después de la entrada (shift positivo: solo
    # usa si hubo una entrada varias barras atrás, dato ya pasado).
    exit_by_hold = entries.shift(hold_bars).fillna(False).astype(bool)

    # Cierre forzoso al abrir el martes si hold_bars todavía no se ha
    # cumplido: aproxima "cierre de la última barra del lunes" sin mirar
    # al futuro, ya que is_tuesday_open solo compara la barra actual con
    # la anterior (dato ya conocido en el momento de generarse la señal).
    exit_fallback = is_tuesday_open

    exits = exit_by_hold | exit_fallback

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits