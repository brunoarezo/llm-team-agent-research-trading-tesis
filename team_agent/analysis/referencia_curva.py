"""La curva de la alternativa trivial: comprar el activo y no hacer nada.

POR QUÉ HACE FALTA UNA SERIE Y NO BASTA EL ESCALAR
    `referencia.contrastar` ya calcula el contraste y `validation_reports` guarda
    su resultado, pero solo como números sueltos: `retorno_referencia`,
    `sharpe_referencia`, `dd_referencia`. Con eso se puede escribir una frase y
    no se puede dibujar una línea.

    Superponer la referencia es lo que convierte un gráfico de rentabilidad en
    una respuesta: sin ella la curva sube y no se sabe si eso es mérito de la
    estrategia o del activo; con ella se ve de un vistazo cuál de las dos cosas
    fue (decisions/0039).

LA FUENTE IMPORTA
    Cambiar de proveedor de precios cambia los resultados, y por eso `sessions`
    guarda `data_source` (decisions/0037). La referencia tiene que dibujarse con
    la MISMA fuente con la que se corrió el backtest, o estaría comparando dos
    mundos distintos.
"""

from __future__ import annotations

import pandas as pd

from team_agent.config.settings import DATA_SOURCE
from team_agent.data.market_data import load


def curva_de_referencia(
    simbolo: str,
    timeframe: str,
    inicio: str,
    fin: str,
    source: str = DATA_SOURCE,
) -> pd.Series:
    """Equity de comprar y mantener, rebasada a 1,0 al principio de la ventana.

    Devuelve una serie vacía —y no lanza— cuando la referencia no existe o no
    tiene sentido. Es el caso normal, no un fallo: un par no se puede "mantener"
    y una estrategia puede referirse a un instrumento sin datos ingestados.
    """
    if not simbolo or "-" in simbolo:
        return pd.Series(dtype=float)

    try:
        df = load(simbolo.lower(), timeframe, source=source, start=inicio, end=fin)
    except (FileNotFoundError, KeyError):
        return pd.Series(dtype=float)

    if df is None or df.empty or "close" not in df:
        return pd.Series(dtype=float)

    # `load` aplica el suelo de fecha del universo, que puede ser anterior al
    # inicio pedido: se recorta aquí para que el rebase caiga DENTRO de la
    # ventana y no en una barra que la estrategia nunca vio.
    precio = df["close"].loc[inicio:fin].dropna()
    if len(precio) < 2:
        return pd.Series(dtype=float)

    return precio / float(precio.iloc[0])
