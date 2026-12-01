import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (0.0, 23.0, "float"),
    "hora_apertura": (0.0, 23.0, "float"),
    "ret_max": (0.005, 0.06, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "ventana_rango": (10, 40, "int"),
}


def _hour_float(index):
    # hora del día en formato decimal, en la zona horaria del propio dataframe
    return pd.Series(index.hour + index.minute / 60.0, index=index)


def _compute(df, hora_cierre, hora_apertura, ventana_rango):
    idx = df.index
    date = idx.normalize()
    hour = _hour_float(idx)
    ts = idx.astype(np.int64)

    # ventana de +/-1h alrededor de cada hora objetivo: en una rejilla de 2h
    # esto engancha exactamente la barra correspondiente, sea cual sea el
    # desfase de la rejilla respecto a la hora objetivo
    diff_cierre = (hour - hora_cierre + 12.0) % 24.0 - 12.0
    diff_apertura = (hour - hora_apertura + 12.0) % 24.0 - 12.0
    mask_cierre = diff_cierre.abs() < 1.0
    mask_apertura = diff_apertura.abs() < 1.0

    # última barra del día dentro de la ventana de cierre de contado japonés
    cierre_ts = pd.Series(np.where(mask_cierre, ts, np.iinfo(np.int64).min), index=idx)
    last_cierre_ts = cierre_ts.groupby(date).transform("max")
    is_cierre_bar = mask_cierre & (ts == last_cierre_ts)

    # primera barra del día dentro de la ventana de apertura de sesión
    apertura_ts = pd.Series(np.where(mask_apertura, ts, np.iinfo(np.int64).max), index=idx)
    first_apertura_ts = apertura_ts.groupby(date).transform("min")
    is_apertura_bar = mask_apertura & (ts == first_apertura_ts)

    # cierre de la barra de apertura, propagado a todas las barras de ese día
    apertura_close = df["close"].where(is_apertura_bar)
    apertura_close_dia = apertura_close.groupby(date).transform("max")

    # bloque horario que compone la sesión de contado (de apertura a cierre)
    if hora_apertura <= hora_cierre:
        en_sesion = (hour >= hora_apertura) & (hour <= hora_cierre)
    else:
        en_sesion = (hour >= hora_apertura) | (hour <= hora_cierre)

    sesion_high_dia = df["high"].where(en_sesion).groupby(date).transform("max")
    sesion_low_dia = df["low"].where(en_sesion).groupby(date).transform("min")
    rango_sesion = sesion_high_dia - sesion_low_dia

    # retorno de la sesión japonesa completa: cierre de la barra de cierre
    # frente al cierre de la barra de apertura, ambos del mismo día
    ret_sesion = df["close"] / apertura_close_dia - 1.0

    # media móvil del rango de sesión sobre sesiones YA CERRADAS (shift(1)
    # excluye la sesión en curso, sin usar ningún dato futuro)
    rango_diario_unico = rango_sesion.groupby(date).first()
    rango_prom_unico = (
        rango_diario_unico.rolling(ventana_rango, min_periods=ventana_rango).mean().shift(1)
    )
    rango_prom = pd.Series(date.map(rango_prom_unico).to_numpy(), index=idx)

    return is_cierre_bar, ret_sesion, rango_sesion, rango_prom


def indicators(df, hora_cierre, hora_apertura, ret_max, rango_mult, ventana_rango):
    is_cierre_bar, ret_sesion, rango_sesion, rango_prom = _compute(
        df, hora_cierre, hora_apertura, ventana_rango
    )

    out = pd.DataFrame(index=df.index)
    out["ret_sesion"] = ret_sesion
    out["rango_sesion"] = rango_sesion
    out["rango_prom"] = rango_prom
    out["ratio_rango"] = rango_sesion / rango_prom
    out["es_barra_cierre"] = is_cierre_bar.astype(float)
    return out


def generate_signals(df, hora_cierre, hora_apertura, ret_max, rango_mult, ventana_rango):
    is_cierre_bar, ret_sesion, rango_sesion, rango_prom = _compute(
        df, hora_cierre, hora_apertura, ventana_rango
    )

    # se evita comprar la prima cuando la sesión japonesa ya liquidó fuerte
    cond_ret = ret_sesion > -ret_max
    # se evita comprar la prima en sesiones anormalmente volátiles
    cond_rango = rango_sesion <= (rango_mult * rango_prom)

    entries = (is_cierre_bar & cond_ret & cond_rango).fillna(False).astype(bool)

    # salida sin excepciones: cierre de la barra siguiente (la reapertura)
    exits = entries.shift(1, fill_value=False).astype(bool)

    return entries, exits