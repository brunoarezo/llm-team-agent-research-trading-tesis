import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima overnight en SP500 1h con filtro de cierre no extremo de la sesión
# americana.
#
# Tesis: la prima de riesgo overnight en índices de EE.UU. se cobra por
# mantener la exposición durante el hueco nocturno. Se compra en la última
# barra horaria de la sesión de contado (hora_cierre) y se liquida en la
# primera barra de la sesión siguiente. El filtro evita entrar cuando el
# cierre de la sesión quedó pegado a un extremo del rango diario (desequilibrio
# de subasta) o cuando el rango de la sesión fue anormalmente amplio respecto
# a su historia reciente (jornada con estrés).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_cierre": (15, 23, "int"),     # hora (servidor) de la última barra de la sesión de contado
    "umbral_bajo": (0.05, 0.30, "float"),  # límite inferior de pos_cierre para no considerarlo "extremo"
    "umbral_alto": (0.70, 0.95, "float"),  # límite superior de pos_cierre para no considerarlo "extremo"
    "rango_n": (5, 30, "int"),           # nº de días para el ATR del rango diario
    "max_rango_rel": (1.0, 3.0, "float"),  # rango de la sesión / ATR máximo admitido (jornada sin estrés)
}


def _componentes(df, hora_cierre, rango_n):
    """Calcula, de forma causal, la posición del cierre en el rango de la
    sesión en curso y el rango de la sesión relativo a su ATR de rango_n
    días. No usa información de barras futuras: el rango del día se acumula
    con cummax/cummin dentro del propio día, y el ATR usa exclusivamente
    días ya cerrados (shift(1))."""

    idx = df.index
    day_key = pd.Series(idx.normalize(), index=idx)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de la sesión en curso, acumulado barra a barra (solo pasado+actual)
    day_high_cum = high.groupby(day_key).cummax()
    day_low_cum = low.groupby(day_key).cummin()
    rango_dia_cum = (day_high_cum - day_low_cum).replace(0, np.nan)

    pos_cierre = (close - day_low_cum) / rango_dia_cum

    # Rango completo de cada día (seguro: solo se usará desplazado un día,
    # es decir referido a jornadas ya cerradas respecto de la barra actual)
    diario = pd.DataFrame({"h": high, "l": low}, index=idx).groupby(day_key).agg(
        day_high=("h", "max"), day_low=("l", "min")
    )
    diario["rango_dia"] = diario["day_high"] - diario["day_low"]
    diario["atr_rango"] = (
        diario["rango_dia"].rolling(rango_n, min_periods=rango_n).mean().shift(1)
    )

    atr_rango_bar = diario["atr_rango"].reindex(day_key.values)
    atr_rango_bar.index = idx

    rango_rel = rango_dia_cum / atr_rango_bar.replace(0, np.nan)

    is_close_bar = pd.Series(idx.hour == hora_cierre, index=idx)
    is_first_bar_of_day = day_key != day_key.shift(1)

    return pos_cierre, rango_dia_cum, atr_rango_bar, rango_rel, is_close_bar, is_first_bar_of_day


def indicators(df, hora_cierre, umbral_bajo, umbral_alto, rango_n, max_rango_rel):
    pos_cierre, rango_dia_cum, atr_rango_bar, rango_rel, is_close_bar, is_first_bar_of_day = (
        _componentes(df, hora_cierre, rango_n)
    )

    out = pd.DataFrame(index=df.index)
    out["pos_cierre"] = pos_cierre
    out["rango_dia"] = rango_dia_cum
    out["atr_rango"] = atr_rango_bar
    out["rango_rel"] = rango_rel
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, hora_cierre, umbral_bajo, umbral_alto, rango_n, max_rango_rel):
    pos_cierre, rango_dia_cum, atr_rango_bar, rango_rel, is_close_bar, is_first_bar_of_day = (
        _componentes(df, hora_cierre, rango_n)
    )

    filtro_no_extremo = pos_cierre.between(umbral_bajo, umbral_alto, inclusive="both")
    filtro_sin_estres = rango_rel < max_rango_rel

    entries = (
        is_close_bar
        & filtro_no_extremo.fillna(False)
        & filtro_sin_estres.fillna(False)
    )

    exits = is_first_bar_of_day

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits