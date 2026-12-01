import pandas as pd
import numpy as np

# Hora de apertura de Tokio en UTC (fija, no optimizada: ~00:00 UTC ~ 09:00 JST)
HORA_INI_UTC = 0
BARRAS_POR_HORA = 4  # timeframe = 15min

PARAM_SPACE = {
    "vent_barras": (2, 12, "int"),     # nº de barras de 15min del tramo inicial de Tokio
    "k_sigma": (0.3, 3.0, "float"),    # umbral de desplazamiento extremo, en sigmas
    "n_ref": (10, 80, "int"),          # nº de sesiones previas para estimar la sigma de referencia
    "horas_sesion": (4, 14, "int"),    # duración de la sesión asiática hasta el cierre/salida
}


def _session_frame(df, hora_ini_utc=HORA_INI_UTC):
    """Construye, sin usar información futura, la partición de sesiones tipo
    Tokio (día de 24h que arranca a hora_ini_utc) y la posición en barras
    dentro de cada sesión."""
    shifted = df.index - pd.Timedelta(hours=hora_ini_utc)
    session_date = pd.Series(shifted.normalize(), index=df.index)
    minutes_in_session = (shifted - shifted.normalize()) / pd.Timedelta(minutes=1)
    bar_in_session = pd.Series((minutes_in_session // 15).astype(int), index=df.index)
    return session_date, bar_in_session


def indicators(df, vent_barras, k_sigma, n_ref, horas_sesion):
    session_date, bar_in_session = _session_frame(df)

    # Retorno acumulado desde la apertura de la sesión hasta la barra actual
    # (valor continuo: solo usa el open del inicio de sesión, ya conocido, y
    # el close de la barra actual).
    session_open = df.groupby(session_date)["open"].transform("first")
    cum_session_ret = df["close"] / session_open - 1.0

    window_end_bar = vent_barras - 1
    is_window_end = bar_in_session == window_end_bar

    # Retorno del tramo inicial, solo definido en la barra de cierre de la
    # ventana de apertura; el resto de barras quedan en NaN.
    tramo_ret_at_we = cum_session_ret.where(is_window_end)

    # Una fila por sesión con el retorno del tramo, en orden cronológico.
    sess_table = pd.DataFrame({"session_date": session_date, "val": tramo_ret_at_we})
    per_session = (
        sess_table.dropna(subset=["val"])
        .drop_duplicates(subset="session_date", keep="first")
        .set_index("session_date")["val"]
        .sort_index()
    )

    # Desviación típica de las n_ref sesiones ANTERIORES (shift(1) excluye la
    # sesión actual, así que solo se usa información ya cerrada de sesiones
    # pasadas: cero lookahead).
    ref_std_per_session = per_session.rolling(n_ref, min_periods=n_ref).std().shift(1)
    ref_std = session_date.map(ref_std_per_session.to_dict())

    exit_bar = int(round(horas_sesion * BARRAS_POR_HORA))

    out = pd.DataFrame(index=df.index)
    out["cum_session_ret"] = cum_session_ret
    out["bar_in_session"] = bar_in_session
    out["ref_std"] = ref_std
    out["tramo_ret_at_we"] = tramo_ret_at_we
    out["umbral_entrada"] = -k_sigma * ref_std
    out["exit_bar"] = exit_bar
    out["window_end_bar"] = window_end_bar
    return out


def generate_signals(df, vent_barras, k_sigma, n_ref, horas_sesion):
    ind = indicators(df, vent_barras, k_sigma, n_ref, horas_sesion)
    session_date, bar_in_session = _session_frame(df)

    ref_std = ind["ref_std"]
    cum_session_ret = ind["cum_session_ret"]
    is_window_end = bar_in_session == ind["window_end_bar"]

    # Señal cruda: en la barra de cierre del tramo, el retorno del tramo es
    # negativo y excede -k_sigma * sigma de referencia.
    raw_signal = (
        is_window_end
        & ref_std.notna()
        & (cum_session_ret < 0)
        & (cum_session_ret < -k_sigma * ref_std)
    )

    # La entrada se ejecuta en la barra SIGUIENTE (shift causal, sin mirar al
    # futuro: en el momento de decidir la entrada ya conocemos raw_signal de
    # la barra anterior, que a su vez se calculó solo con barras cerradas).
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    # Precio de entrada: se fija en la barra de entrada y se mantiene
    # constante (forward-fill causal, solo hacia adelante) mientras dure la
    # sesión; en sesiones sin entrada queda en NaN.
    entry_price = df["close"].where(entries)
    entry_price = entry_price.groupby(session_date).ffill()

    recupera = (
        entry_price.notna()
        & ref_std.notna()
        & ((df["close"] - entry_price) / entry_price >= (k_sigma / 2.0) * ref_std)
    )

    exit_bar = ind["exit_bar"]
    hora_salida_hit = bar_in_session == exit_bar

    exits = (hora_salida_hit | recupera).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits