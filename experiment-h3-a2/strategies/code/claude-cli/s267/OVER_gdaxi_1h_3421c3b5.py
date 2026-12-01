import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_calma": (5, 40, "int"),
    "calma_mult": (0.5, 1.5, "float"),
    "vol_mult": (0.5, 1.5, "float"),
    "hora_apertura": (7, 11, "int"),
    "hora_cierre": (15, 19, "int"),
}


def _session_stats(df):
    """Agrega high/low/volume por sesion (dia calendario) usando solo las
    barras de esa sesion. No introduce fuga de informacion por si mismo:
    la fuga se evita mas adelante, desplazando (shift) estas series al
    nivel de sesion antes de mapearlas de vuelta a las barras."""
    session_date = df.index.normalize()
    session_date_s = pd.Series(session_date, index=df.index)

    daily_high = df["high"].groupby(session_date).max()
    daily_low = df["low"].groupby(session_date).min()
    daily_vol = df["volume"].groupby(session_date).sum()

    daily = pd.DataFrame({
        "rango": daily_high - daily_low,
        "volumen": daily_vol,
    })
    return session_date_s, daily


def indicators(df, n_calma, calma_mult, vol_mult, hora_apertura, hora_cierre):
    session_date_s, daily = _session_stats(df)

    # Estadisticos de la sesion previa YA CERRADA (shift(1) a nivel de
    # sesion) y su media sobre las n_calma sesiones previas a esa.
    rango_prev = daily["rango"].shift(1)
    vol_prev = daily["volumen"].shift(1)
    rango_media_prev = daily["rango"].shift(1).rolling(n_calma, min_periods=n_calma).mean()
    vol_media_prev = daily["volumen"].shift(1).rolling(n_calma, min_periods=n_calma).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_sesion_prev"] = session_date_s.map(rango_prev)
    out["rango_media_prev"] = session_date_s.map(rango_media_prev)
    out["vol_sesion_prev"] = session_date_s.map(vol_prev)
    out["vol_media_prev"] = session_date_s.map(vol_media_prev)
    out["calma_ratio"] = out["rango_sesion_prev"] / out["rango_media_prev"]
    out["vol_ratio"] = out["vol_sesion_prev"] / out["vol_media_prev"]

    hora = df.index.hour
    out["es_cierre_contado"] = (hora == hora_cierre).astype(int)
    out["es_apertura_europea"] = (hora == hora_apertura).astype(int)

    return out


def generate_signals(df, n_calma, calma_mult, vol_mult, hora_apertura, hora_cierre):
    ind = indicators(df, n_calma, calma_mult, vol_mult, hora_apertura, hora_cierre)

    sesion_calma = (
        (ind["rango_sesion_prev"] < calma_mult * ind["rango_media_prev"])
        & (ind["vol_sesion_prev"] < vol_mult * ind["vol_media_prev"])
    )

    es_ultima_barra_cierre = ind["es_cierre_contado"] == 1
    es_primera_barra_apertura = ind["es_apertura_europea"] == 1

    entries = (sesion_calma & es_ultima_barra_cierre).fillna(False)
    exits = es_primera_barra_apertura.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits