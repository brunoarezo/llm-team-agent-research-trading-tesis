import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_max": (0.01, 0.10, "float"),
    "cierre_k": (0.05, 0.60, "float"),
    "sma_regimen": (20, 150, "int"),
}


def _session_hours(df):
    horas = df.index.hour
    hora_apertura = int(horas.min())
    hora_cierre = int(horas.max())
    return hora_apertura, hora_cierre


def indicators(df, caida_max, cierre_k, sma_regimen):
    hora_apertura, hora_cierre = _session_hours(df)

    dia = pd.Series(df.index.normalize(), index=df.index)
    last_bar = df.index.hour == hora_cierre
    first_bar = df.index.hour == hora_apertura

    # Apertura de la sesion en curso: ya conocida, es la primera barra del mismo dia.
    open_dia = df.groupby(dia)["open"].transform("first")
    retorno_sesion = df["close"] / open_dia - 1.0

    # Calidad del cierre de la barra actual: posicion del close dentro de su rango.
    rango = df["high"] - df["low"]
    rango_seguro = rango.replace(0.0, np.nan)
    pos_cierre_barra = (df["close"] - df["low"]) / rango_seguro

    # Cierres diarios reconstruidos (uno por dia) y su media movil.
    cierre_diario = df.groupby(dia)["close"].last()
    sma_diaria = cierre_diario.rolling(sma_regimen, min_periods=sma_regimen).mean()
    sma_diaria_prev = sma_diaria.shift(1)

    sma_incluye_hoy = dia.map(sma_diaria)
    sma_hasta_ayer = dia.map(sma_diaria_prev)
    # En la ultima barra del dia el cierre de hoy ya es conocido: se puede usar la
    # sma que lo incorpora. En cualquier otra barra del dia solo se conoce lo
    # cerrado hasta el dia anterior (no se asoma al resto del dia en curso).
    sma_regimen_val = pd.Series(
        np.where(last_bar, sma_incluye_hoy, sma_hasta_ayer), index=df.index
    )

    out = pd.DataFrame(
        {
            "retorno_sesion": retorno_sesion,
            "pos_cierre_barra": pos_cierre_barra,
            "sma_regimen": sma_regimen_val,
            "last_bar": last_bar.astype(float),
            "first_bar": first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, caida_max, cierre_k, sma_regimen):
    ind = indicators(df, caida_max, cierre_k, sma_regimen)

    last_bar = ind["last_bar"] > 0.5
    first_bar = ind["first_bar"] > 0.5

    no_liquidacion = ind["retorno_sesion"] > -caida_max
    cierre_ordenado = ind["pos_cierre_barra"] > cierre_k
    en_regimen = df["close"] > ind["sma_regimen"]

    entries = (last_bar & no_liquidacion & cierre_ordenado & en_regimen).fillna(False)
    exits = first_bar.fillna(False)

    return entries, exits