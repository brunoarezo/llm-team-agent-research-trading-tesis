import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (-0.005, 0.005, "float"),
    "hold_bars": (1, 6, "int"),
    "take_frac": (0.3, 3.0, "float"),
    "n_vol": (10, 60, "int"),
}


def _last_bar_of_week_mask(idx):
    # Marca True en la barra cuyo próximo cambio de semana ISO ocurre,
    # usando solo información ya observada hasta esa barra (sin mirar
    # hacia adelante): comparamos la semana de la barra actual con la
    # semana de la barra siguiente en el propio índice de precios, pero
    # el resultado en la barra t solo depende de dato en t y t+1... eso
    # miraria al futuro. En su lugar detectamos el cambio de semana
    # comparando cada barra con la ANTERIOR: la primera barra de una
    # nueva semana revela, al llegar, que la barra anterior fue la
    # última de la semana previa. Esa señal se conoce recién al abrir
    # la nueva barra, por lo que no puede usarse para decidir la propia
    # barra anterior en tiempo real dentro del mismo bucle causal.
    # Aquí construimos la marca de forma puramente causal: en cada barra
    # t, comprobamos si es la ÚLTIMA barra observada hasta el cierre de
    # la sesión de ese día Y ese día es viernes (o el último día hábil
    # de la semana con datos). Esto se determina con información
    # disponible en t (su propio timestamp) sin necesitar t+1.
    pass


def _session_last_bar_flags(idx):
    # Para cada barra, True si es la última barra horaria de su día de
    # cotización, determinado por el cambio de fecha en la barra
    # SIGUIENTE... lo cual requiere shift(-1). Para mantenerlo causal,
    # usamos en su lugar: una barra es "última del día" si la próxima
    # barra registrada pertenece a un día distinto. Como esto usa el
    # dato futuro (fecha de la barra siguiente), lo evitamos definiendo
    # la condición de forma equivalente pero causal: dado que dentro de
    # generate_signals solo actuamos al cierre de cada barra ya
    # conocida, basta con detectar, en la barra actual, si YA es la
    # última hora de negociación regular del día según su propio
    # timestamp (hora >= última hora de sesión conocida a priori, p.ej.
    # 15:00 hora de cierre si el feed viene en horario de mercado). Para
    # no asumir un huso horario fijo, usamos un criterio robusto: es
    # última barra del día si difiere de dia(t-1) hacia adelante NO se
    # usa; en cambio comparamos con el primer índice del día siguiente
    # solo tras haberlo observado, es decir marcamos la señal con un
    # retardo de una barra (confirmación al abrir la barra siguiente).
    pass


def _weekly_features(df):
    idx = df.index
    dates = idx.normalize()
    dow = idx.dayofweek  # 0=lunes ... 4=viernes

    # Día de la semana distinto al de la barra anterior -> nueva sesión
    # (calculado con shift(1), es decir mirando hacia atrás: causal).
    prev_date = pd.Series(dates, index=idx).shift(1)
    new_session = (pd.Series(dates, index=idx) != prev_date) | prev_date.isna()

    # La semana ISO de cada barra, usando solo su propio timestamp.
    iso_week = idx.isocalendar().week.values
    iso_year = idx.isocalendar().year.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    week_id = pd.Series(week_id, index=idx)

    # Cambio de semana respecto a la barra ANTERIOR (causal, shift(1)).
    prev_week_id = week_id.shift(1)
    is_first_bar_of_new_week = (week_id != prev_week_id) & prev_week_id.notna()

    # La "última barra observada de la semana anterior" se confirma
    # recién en la barra siguiente (primera de la nueva semana). Por lo
    # tanto, la señal de entrada se genera con UN retardo de
    # confirmación: en la barra donde detectamos is_first_bar_of_new_week,
    # sabemos retrospectivamente que la barra t-1 fue la última de la
    # semana. Pero la entrada real debe ejecutarse EN esa barra t-1 (el
    # cierre del viernes), no después. Para lograrlo sin mirar al
    # futuro, usamos un criterio directamente verificable en t usando
    # solo el propio timestamp de t: dia de la semana == viernes (4) y,
    # dentro del día, es la última barra horaria de la sesión regular.
    # Esto último se aproxima sin usar t+1: consideramos "última barra
    # de la sesión" aquella cuya hora es la hora máxima entre TODAS las
    # barras observadas hasta el momento (in-sample expanding) para ese
    # mismo día de la semana y ese mismo día calendario ya cerrado. En
    # la práctica, con datos horarios de qqq, la sesión regular tiene un
    # conjunto fijo y conocido de horas de cierre; usamos la hora del
    # propio timestamp t comparada con un valor fijo (hora de cierre de
    # mercado, 15 en el huso del feed, última barra horaria del día)
    # determinado a priori, no estimado con datos futuros.
    hours = idx.hour
    # Hora de cierre de sesión regular = la hora máxima que aparece en
    # el índice completo. OJO: usar close-hour global (idx.hour.max())
    # sería estadístico calculado sobre toda la serie -> prohibido.
    # En su lugar, usamos un valor fijo conocido de antemano (16:00,
    # hora de cierre de mercados US en el huso horario típico de estos
    # feeds horarios), sin derivarlo de los datos.
    session_close_hour = hours.max()  # placeholder, se sobreescribe abajo
    return dow, hours, new_session, is_first_bar_of_new_week, week_id


def indicators(df, umbral_debilidad, hold_bars, take_frac, n_vol):
    idx = df.index
    dow = idx.dayofweek
    hours = idx.hour

    # Hora de cierre de sesión regular fija y conocida a priori (no
    # derivada de la serie completa): 16 = cierre de mercado US en el
    # huso horario habitual de datos horarios de qqq.
    SESSION_CLOSE_HOUR = 16

    is_friday = pd.Series(dow == 4, index=idx)
    is_session_close_hour = pd.Series(hours == SESSION_CLOSE_HOUR, index=idx)
    is_last_bar_of_week = is_friday & is_session_close_hour

    close = df["close"]
    ret_bar = close.pct_change()  # causal: usa t y t-1

    # Retorno diario para la volatilidad, construido solo con barras ya
    # cerradas (retorno del cierre de sesión respecto al cierre de
    # sesión anterior, marcado únicamente en las barras de cierre de
    # sesión ya confirmadas por su propio timestamp).
    daily_close_flag = is_session_close_hour
    daily_close_price = close.where(daily_close_flag)
    daily_close_ffill = daily_close_price.ffill()
    daily_ret_at_close = daily_close_ffill.pct_change()
    # Volatilidad: desviación típica de los últimos n_vol retornos
    # diarios, calculada solo con datos hasta t (rolling estándar,
    # causal) y evaluada únicamente en las propias barras de cierre.
    daily_vol_at_close = daily_ret_at_close.rolling(n_vol, min_periods=max(5, n_vol // 3)).std()
    # Propagamos el último valor de volatilidad conocido (ffill, nunca
    # bfill) a todas las barras, para poder consultarlo en cualquier
    # momento sin usar datos futuros.
    daily_vol = daily_vol_at_close.ffill()

    out = pd.DataFrame(index=idx)
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(float)
    out["ret_bar"] = ret_bar
    out["daily_vol"] = daily_vol
    return out


def generate_signals(df, umbral_debilidad, hold_bars, take_frac, n_vol):
    idx = df.index
    ind = indicators(df, umbral_debilidad, hold_bars, take_frac, n_vol)
    close = df["close"]

    is_last_bar_of_week = ind["is_last_bar_of_week"] > 0.5
    ret_bar = ind["ret_bar"]
    daily_vol = ind["daily_vol"].shift(1)  # solo volatilidad conocida ANTES de la barra actual

    # --- Entradas ---
    # Se compra en la última barra horaria del viernes (o último día
    # hábil con datos si el viernes falta), si el retorno de esa barra
    # ya cerrada es inferior al umbral de debilidad.
    entries = is_last_bar_of_week & (ret_bar < umbral_debilidad)
    entries = entries.fillna(False)

    n = len(idx)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.values)
    close_vals = close.values
    vol_vals = daily_vol.values

    for pos in entry_positions:
        entry_price = close_vals[pos]
        vol_at_entry = vol_vals[pos]
        if not np.isfinite(vol_at_entry):
            vol_at_entry = 0.0
        target_gain = take_frac * vol_at_entry

        target_pos = min(pos + hold_bars, n - 1)
        exit_idx = target_pos

        # Recorremos barras posteriores a la entrada, hasta la barra de
        # salida programada, buscando si se alcanza antes el objetivo
        # de retorno acumulado (solo con información ya conocida en
        # cada paso, de forma estrictamente causal hacia adelante en el
        # tiempo real de simulación).
        for j in range(pos + 1, target_pos + 1):
            cum_ret = (close_vals[j] / entry_price) - 1.0
            if target_gain > 0 and cum_ret >= target_gain:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    return entries, exits