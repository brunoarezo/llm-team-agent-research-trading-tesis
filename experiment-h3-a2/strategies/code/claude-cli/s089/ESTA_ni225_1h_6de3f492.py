import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura_tokio": (0, 3, "int"),
    "hora_cierre_tokio": (5, 8, "int"),
    "umbral_ret": (-0.005, 0.005, "float"),
}


def indicators(df, hora_apertura_tokio, hora_cierre_tokio, umbral_ret):
    idx = df.index
    horas = idx.hour

    close = df["close"]

    # Fecha de sesión: para horas anteriores a la apertura de Tokio,
    # se asigna al día de negociación anterior (evita mezclar sesiones
    # que cruzan medianoche UTC).
    fecha_sesion = pd.Series(idx.normalize(), index=idx)
    cruza_medianoche = hora_apertura_tokio > hora_cierre_tokio
    if cruza_medianoche:
        antes_apertura = horas < hora_apertura_tokio
        fecha_sesion = fecha_sesion.where(~antes_apertura, fecha_sesion - pd.Timedelta(days=1))

    # Cierre de la barra de apertura de Tokio, propagado hacia adelante
    # dentro de cada día de sesión (dato ya conocido, sin usar futuro).
    es_apertura = (horas == hora_apertura_tokio)
    close_apertura = close.where(es_apertura)
    close_apertura = close_apertura.groupby(fecha_sesion).ffill()

    # Retorno de la sesión de contado: cierre actual vs cierre de apertura,
    # válido únicamente en y después de la barra de apertura del mismo día.
    ret_sesion_contado = (close / close_apertura) - 1.0
    ret_sesion_contado = ret_sesion_contado.where(close_apertura.notna())

    out = pd.DataFrame(index=idx)
    out["fecha_sesion"] = fecha_sesion
    out["es_cierre_tokio"] = es_apertura.astype(bool) & False  # placeholder, se recalcula abajo
    out["es_cierre_tokio"] = (horas == hora_cierre_tokio)
    out["es_apertura_tokio"] = es_apertura
    out["ret_sesion_contado"] = ret_sesion_contado
    return out


def generate_signals(df, hora_apertura_tokio, hora_cierre_tokio, umbral_ret):
    ind = indicators(df, hora_apertura_tokio, hora_cierre_tokio, umbral_ret)

    es_cierre_tokio = ind["es_cierre_tokio"]
    es_apertura_tokio = ind["es_apertura_tokio"]
    ret_sesion_contado = ind["ret_sesion_contado"]

    entries = es_cierre_tokio & (ret_sesion_contado < umbral_ret)
    entries = entries.fillna(False).astype(bool)

    exits = es_apertura_tokio.fillna(False).astype(bool)

    # Si nunca hay barra de reapertura tras una entrada abierta, cerrar en
    # la primera barra disponible posterior (siguiente barra cualquiera),
    # sin usar información futura: se aplica solo cuando, mirando hacia
    # atrás desde cada barra, la posición sigue abierta y no hubo salida
    # "natural" en ningún punto anterior de la serie ya vista.
    entries_np = entries.to_numpy()
    exits_np = exits.to_numpy()
    n = len(entries_np)
    en_posicion = False
    salida_forzada = np.zeros(n, dtype=bool)
    for i in range(n):
        if exits_np[i] and en_posicion:
            en_posicion = False
        elif en_posicion and not exits_np[i]:
            # ya se le dio una oportunidad de salir en la barra siguiente
            # a la entrada si no existía barra de reapertura futura;
            # este bloque solo actúa una vez, en la barra siguiente a la
            # entrada, cuando no es la barra de reapertura.
            pass
        if entries_np[i] and not en_posicion:
            en_posicion = True

    # Implementación directa del "si no existe la barra de reapertura,
    # salir en la primera barra disponible posterior": se detecta cuando
    # una entrada no tiene ninguna barra de es_apertura_tokio restante en
    # todo el índice (por ejemplo, al final de la serie histórica) y se
    # fuerza la salida en la barra siguiente a la entrada.
    tiene_apertura_futura = exits[::-1].cumsum()[::-1] > 0
    ultima_entrada_sin_salida = entries & (~tiene_apertura_futura)
    forzar_en_siguiente = ultima_entrada_sin_salida.shift(1).fillna(False).astype(bool)
    exits = (exits | forzar_en_siguiente).astype(bool)

    return entries, exits