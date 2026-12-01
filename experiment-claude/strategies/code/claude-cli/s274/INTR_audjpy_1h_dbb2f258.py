import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "umbral_ret": (0.5, 3.0, "float"),
    "hold_barras": (4, 12, "int"),
    "hora_corte": (12, 20, "int"),
}


def _session_return(df, hora_corte):
    """
    Retorno acumulado de la sesión previa (la que terminó en la barra
    cuya hora == hora_corte), expresado como valor conocido en cada barra
    posterior hasta que empieza la sesión de Tokio (hora == 0).
    Todo se calcula con información ya cerrada (shift, sin mirar al futuro).
    """
    horas = df.index.hour

    # Marca de fin de sesión previa: la barra en hora_corte, cerrada.
    es_cierre_sesion = pd.Series(horas == hora_corte, index=df.index)

    # Retorno log de la barra actual (usa solo close actual y anterior).
    log_ret = np.log(df["close"] / df["close"].shift(1))

    # Acumulamos el retorno desde el inicio de sesión (hora==0) hasta
    # hora_corte, usando solo información pasada dentro de cada día.
    dia = df.index.normalize()
    ret_acum_dia = log_ret.groupby(dia).cumsum()

    # El retorno de la sesión previa queda "fijado" en la barra de cierre
    # de sesión y se propaga hacia adelante (ffill) hasta la siguiente
    # marca, sin usar información futura: solo se sostiene el último valor
    # conocido.
    ret_sesion_prev = ret_acum_dia.where(es_cierre_sesion)
    ret_sesion_prev = ret_sesion_prev.ffill()

    return ret_sesion_prev


def indicators(df, n_sesiones, umbral_ret, hold_barras, hora_corte):
    ret_sesion_prev = _session_return(df, hora_corte)

    # Volatilidad histórica del retorno de sesión previa (usando valores
    # ya fijados en barras de cierre anteriores, shift(1) para no incluir
    # la observación actual todavía "en formación" entre marcas).
    ret_en_cierre = ret_sesion_prev.where(df.index.hour == hora_corte)
    ret_en_cierre_hist = ret_en_cierre.ffill().shift(1)

    std_sesion = ret_en_cierre_hist.rolling(
        window=n_sesiones, min_periods=max(5, n_sesiones // 3)
    ).std()

    z_sesion_prev = ret_sesion_prev / std_sesion.replace(0, np.nan)

    apertura_tokio = pd.Series(df.index.hour == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_prev"] = ret_sesion_prev
    out["std_sesion"] = std_sesion
    out["z_sesion_prev"] = z_sesion_prev
    out["apertura_tokio"] = apertura_tokio.astype(float)

    return out


def generate_signals(df, n_sesiones, umbral_ret, hold_barras, hora_corte):
    ind = indicators(df, n_sesiones, umbral_ret, hold_barras, hora_corte)

    apertura_tokio = df.index.hour == 0
    debilidad_previa = ind["z_sesion_prev"] < -umbral_ret

    entries = pd.Series(apertura_tokio & debilidad_previa.values, index=df.index)
    entries = entries.fillna(False)

    exits = entries.shift(hold_barras).fillna(False).astype(bool)

    return entries, exits