import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ny_start_hour": (12, 18, "int"),
    "ny_end_hour": (19, 23, "int"),
    "n_sesiones": (10, 60, "int"),
    "percentil": (40.0, 85.0, "float"),
    "h_barras": (2, 8, "int"),
}


def _ny_session_return(df, ny_start_hour, ny_end_hour):
    """Retorno agregado (suma de log-retornos) de las barras cuyo cierre
    cae dentro de la ventana horaria de Nueva York [ny_start_hour, ny_end_hour),
    usando exclusivamente barras ya cerradas (hora del timestamp de cierre)."""
    log_ret = np.log(df["close"] / df["close"].shift(1))
    hour = df.index.hour

    in_ny_window = (hour >= ny_start_hour) & (hour < ny_end_hour)

    # Identificador de "día de sesión NY": la fecha calendario del cierre.
    # Como usamos solo barras ya cerradas y agrupamos por día, cada grupo
    # queda completo antes de que empiece el día siguiente.
    session_day = pd.Series(df.index.normalize(), index=df.index)

    masked_ret = log_ret.where(in_ny_window, 0.0)
    # Suma acumulada por día de las barras dentro de la ventana NY
    grouped = masked_ret.groupby(session_day).cumsum()

    # El retorno de sesión "final" es el valor acumulado en la última barra
    # de la ventana NY de ese día; lo propagamos hacia adelante (ffill)
    # hasta que arranque la siguiente ventana NY, sin usar información futura.
    last_ny_bar = in_ny_window & (~in_ny_window.shift(-1).fillna(False).infer_objects(copy=False))
    # No usamos shift(-1) real; reconstruimos "última barra de ventana" de forma causal:
    # una barra es la última de la ventana NY si es NY y la siguiente barra (futura)
    # no lo es -> eso mira al futuro, así que lo evitamos y usamos otro enfoque:
    return masked_ret, in_ny_window, session_day


def _ny_closed_session_return_causal(df, ny_start_hour, ny_end_hour):
    """Calcula, de forma causal, el retorno acumulado de la sesión de NY
    más reciente que ya está completamente cerrada al momento de cada barra.
    No mira nunca hacia adelante: solo usa información pasada o presente.
    """
    log_ret = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    hour = pd.Series(df.index.hour, index=df.index)
    in_ny = (hour >= ny_start_hour) & (hour < ny_end_hour)

    day = pd.Series(df.index.normalize(), index=df.index)

    # Retorno acumulado dentro de la ventana NY del día en curso (0 fuera de ventana)
    masked = log_ret.where(in_ny, 0.0)
    cum_in_day = masked.groupby(day).cumsum()

    # Valor de la sesión NY del día = suma total de esa ventana en ese día.
    # Lo calculamos como el último valor de cum_in_day dentro de cada día
    # que tuvo barras NY, y lo propagamos con ffill barra a barra (causal:
    # solo usa el pasado, ya que ffill no mira al futuro).
    day_ny_total = cum_in_day.where(in_ny)
    day_ny_total = day_ny_total.groupby(day).ffill()
    # El total final de la ventana de ese día es el último valor no-nulo
    # observado hasta el momento dentro del propio día (causal).
    session_return_running = day_ny_total.ffill()

    # "Sesión de NY completamente cerrada": solo es válida a partir del
    # momento en que ya pasó la última hora de la ventana NY (hour >= ny_end_hour)
    # o estamos en un día posterior. Antes de eso, no hay valor todavía (NaN).
    closed_mask = (hour >= ny_end_hour) | (day > day.groupby(day).transform("first") * 0 + day)  # placeholder, reemplazado abajo
    return session_return_running, in_ny, day, hour


def _closed_ny_return(df, ny_start_hour, ny_end_hour):
    """Retorno de la sesión de Nueva York previa, garantizado ya cerrada,
    disponible de forma causal en cada barra (sin mirar al futuro).

    Método:
    1. Calculamos el retorno acumulado (suma de log-retornos) dentro de la
       ventana horaria NY de cada día.
    2. Ese acumulado, mediante ffill, queda "congelado" en su valor final
       en cuanto termina la ventana NY de ese día (porque deja de sumarse).
    3. Usamos shift(1) sobre el valor congelado para asegurar que, en la
       primera barra de Tokio, usamos el valor calculado con la barra
       anterior (ya cerrada), nunca la barra actual.
    """
    log_ret = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    hour = df.index.hour
    in_ny = (hour >= ny_start_hour) & (hour < ny_end_hour)

    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)

    masked = log_ret.where(in_ny, 0.0)
    cum_in_day = masked.groupby(day_series).cumsum()

    # Congelamos: fuera de la ventana NY, mantenemos el último valor
    # acumulado dentro de ese mismo día (ffill dentro del grupo-día).
    frozen = cum_in_day.where(in_ny)
    frozen = frozen.groupby(day_series).ffill()
    frozen = frozen.fillna(0.0)

    # Desplazamos una barra: el valor disponible "al inicio" de una barra
    # es el calculado hasta el cierre de la barra anterior. Esto asegura
    # que la primera barra de Tokio use el acumulado ya cerrado de NY,
    # y no incorpore su propio retorno (que pertenece a Tokio).
    closed_ny_return = frozen.shift(1).fillna(0.0)

    return closed_ny_return


def _tokyo_window_mask(df, ny_end_hour):
    """Ventana de Tokio: horas posteriores al cierre de NY hasta antes de
    que vuelva a abrir la ventana NY del mismo/siguiente día. Aproximamos
    la sesión de Tokio como las horas [ny_end_hour, ny_start_hour) del
    reloj, es decir, todo lo que no es ventana de NY."""
    hour = df.index.hour
    return hour


def indicators(df, ny_start_hour, ny_end_hour, n_sesiones, percentil, h_barras):
    closed_ny_return = _closed_ny_return(df, ny_start_hour, ny_end_hour)

    hour = pd.Series(df.index.hour, index=df.index)
    is_first_tokyo_bar = (hour == ny_end_hour)

    # Serie de retornos de sesión NY solo en las barras donde son "nuevos"
    # (primera barra de Tokio), para construir el percentil histórico
    # usando exclusivamente sesiones ya cerradas y pasadas.
    ny_return_at_tokyo_open = closed_ny_return.where(is_first_tokyo_bar)
    ny_return_ffill = ny_return_at_tokyo_open.ffill()

    # Percentil rolling causal: para cada barra, el percentil p de los
    # últimos n_sesiones valores de ny_return_at_tokyo_open ya observados
    # (excluyendo el valor actual, usando shift(1) sobre la serie de eventos).
    ny_events = ny_return_at_tokyo_open.dropna()
    threshold_events = ny_events.shift(1).rolling(
        window=n_sesiones, min_periods=max(5, n_sesiones // 3)
    ).apply(lambda x: np.percentile(np.abs(x), percentil), raw=True)

    threshold_full = pd.Series(index=df.index, dtype=float)
    threshold_full.loc[threshold_events.index] = threshold_events.values
    threshold_full = threshold_full.ffill()

    out = pd.DataFrame(index=df.index)
    out["closed_ny_return"] = closed_ny_return
    out["is_first_tokyo_bar"] = is_first_tokyo_bar
    out["ny_return_ffill"] = ny_return_ffill
    out["abs_threshold"] = threshold_full
    out["bars_since_tokyo_open"] = (
        is_first_tokyo_bar.astype(int)
        .groupby((is_first_tokyo_bar.cumsum()))
        .cumsum()
        - 1
    )
    return out


def generate_signals(df, ny_start_hour, ny_end_hour, n_sesiones, percentil, h_barras):
    ind = indicators(df, ny_start_hour, ny_end_hour, n_sesiones, percentil, h_barras)

    is_first_tokyo_bar = ind["is_first_tokyo_bar"]
    ny_ret = ind["closed_ny_return"]
    threshold = ind["abs_threshold"]

    valid = is_first_tokyo_bar & threshold.notna() & ny_ret.notna()
    condicion = (ny_ret > 0) & (ny_ret.abs() > threshold)

    entries = (valid & condicion).fillna(False)

    # Salida h barras después de cada entrada (dentro de la ventana de Tokio),
    # calculada de forma causal contando barras transcurridas desde la entrada.
    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for pos in entry_positions:
        exit_pos = pos + h_barras
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[-1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits