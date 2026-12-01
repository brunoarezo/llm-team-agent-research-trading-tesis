import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.005, 0.05, "float"),      # hueco bajista mínimo exigido (0.5% a 5%)
    "act_mult": (0.3, 1.0, "float"),        # techo de actividad relativa (volumen barra1 / mediana)
    "ult_n": (5, 30, "int"),                # nº de sesiones previas para la mediana de actividad
    "hold_bars": (1, 6, "int"),             # barras mantenidas tras la entrada
    "frac_absorb": (0.1, 0.6, "float"),     # posición mínima del close dentro del rango de la barra1
}


def indicators(df, gap_min, act_mult, ult_n, hold_bars, frac_absorb):
    idx = df.index
    dates = pd.Series(idx.date, index=idx)

    # Primera barra de cada sesión: se detecta comparando con la fecha de la barra ANTERIOR
    # (solo usa información pasada; la primera fila del df también queda marcada como True).
    is_first_bar = dates.ne(dates.shift(1))

    # Cierre de la sesión anterior visto desde la primera barra de la sesión actual: es
    # simplemente el close de la fila inmediatamente anterior (última barra de la sesión previa).
    prev_close_raw = df["close"].shift(1)

    # gap solo tiene sentido en la primera barra de cada sesión, pero se calcula para todas
    # las filas sin usar nada futuro.
    gap = df["open"] / prev_close_raw - 1.0

    # Mediana de volumen de las primeras barras de sesión de las ult_n sesiones ANTERIORES
    # (excluyendo la sesión actual): se construye sobre la subserie de primeras barras,
    # se desplaza 1 posición (para excluir la sesión en curso) y se calcula el rolling median.
    first_bar_vol = df.loc[is_first_bar, "volume"]
    med_prior = first_bar_vol.shift(1).rolling(ult_n, min_periods=ult_n).median()

    median_activity = pd.Series(np.nan, index=df.index)
    median_activity.loc[first_bar_vol.index] = med_prior.values

    activity_ratio = df["volume"] / median_activity

    # Posición del close dentro del rango de la propia barra (información contemporánea,
    # no futura): mide cuánta absorción hizo el creador de mercado en esa misma barra.
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_position = (df["close"] - df["low"]) / bar_range

    # Cierre de la sesión anterior propagado a lo largo de toda la sesión actual, usando
    # solo el valor conocido en la primera barra (ffill solo mira hacia atrás).
    prev_close_session = prev_close_raw.where(is_first_bar).ffill()

    # Última barra de la sesión regular: se determina por la hora de la PROPIA barra
    # (horario fijo de sesión regular NYSE con barras de 1h: la última barra abre a las
    # 15:00/15:30 antes del cierre a las 16:00). No depende de filas futuras.
    is_last_bar = pd.Series(idx.hour >= 15, index=df.index)

    out = pd.DataFrame(
        {
            "gap": gap,
            "activity_ratio": activity_ratio,
            "close_position": close_position,
            "prev_close_session": prev_close_session,
            "is_first_bar": is_first_bar.astype(int),
            "is_last_bar": is_last_bar.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min, act_mult, ult_n, hold_bars, frac_absorb):
    ind = indicators(df, gap_min, act_mult, ult_n, hold_bars, frac_absorb)

    condition_a = ind["gap"] < -gap_min
    condition_b = ind["activity_ratio"] < act_mult
    condition_c = ind["close_position"] > frac_absorb

    signal_first_bar = (ind["is_first_bar"] == 1) & condition_a & condition_b & condition_c
    signal_first_bar = signal_first_bar.fillna(False)

    # Entrada en la apertura de la SEGUNDA barra de la sesión: se ejecuta la barra
    # siguiente a la que confirmó las tres condiciones (información ya cerrada).
    entries = signal_first_bar.shift(1, fill_value=False)

    # Salida por tiempo: al cierre de la barra hold_bars posterior a la entrada.
    exit_hold = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el hueco se cerró (close supera el close de la sesión anterior).
    exit_gap_closed = (df["close"] > ind["prev_close_session"]).fillna(False)

    # Cierre forzoso en la última barra de la sesión regular: nunca overnight.
    exit_last_bar = ind["is_last_bar"] == 1

    exits = exit_hold | exit_gap_closed | exit_last_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits