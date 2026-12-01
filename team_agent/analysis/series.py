"""Reducir una serie de ~200.000 puntos a algo que un gráfico pueda dibujar.

POR QUÉ NO SE MUESTREA CADA N
    Un tramo de cuatro años en barras de 5 minutos son ~200.000 puntos, y ningún
    gráfico de 800px muestra más de mil. Pero tomar uno de cada cien borra los
    extremos, y el extremo de una curva de drawdown ES el dato: el máximo
    drawdown cae en un único punto, y un muestreo regular lo pierde casi seguro.
    El gráfico quedaría mintiendo sobre lo peor que le pasó a la estrategia.

CÓMO SE HACE
    Se parte la serie en tramos iguales y de cada tramo se conservan su mínimo y
    su máximo, en el orden temporal en que ocurren. Es el mismo criterio con el
    que un osciloscopio dibuja una señal que no cabe en la pantalla: la
    envolvente se conserva aunque el detalle se pierda.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _marca(t) -> str:
    """El índice real es de fechas; si llega otro, se degrada en vez de romper."""
    return t.isoformat() if hasattr(t, "isoformat") else str(t)


def decimar(s: pd.Series, n: int = 2000) -> list[dict]:
    if s.empty:
        return []
    if len(s) <= n:
        return [{"t": _marca(t), "v": float(v)} for t, v in s.items()]

    # Dos puntos por tramo (el mínimo y el máximo), así que la mitad de tramos.
    tramos = max(1, n // 2)
    grupo = (np.arange(len(s)) * tramos) // len(s)

    guardar: set[int] = {0, len(s) - 1}
    valores = s.to_numpy()
    for g in range(tramos):
        idx = np.flatnonzero(grupo == g)
        if not idx.size:
            continue
        guardar.add(int(idx[np.argmin(valores[idx])]))
        guardar.add(int(idx[np.argmax(valores[idx])]))

    return [{"t": _marca(s.index[i]), "v": float(valores[i])}
            for i in sorted(guardar)]


def serie_en(serie: pd.Series, marcas: list[dict]) -> list[dict]:
    """Muestrea una serie en los instantes de otra ya decimada: un punto por
    marca, o ninguno — nunca algo entre medio.

    Los gráficos emparejan las series por posición, así que las que se comparan
    tienen que tener el mismo largo y las mismas marcas de tiempo. Dos cosas lo
    impiden si no se fuerza:

      · cubren periodos distintos —la equity de una estrategia solo tiene las
        barras del backtest y la referencia de mercado las tiene todas—;
      · `decimar` devuelve un número VARIABLE de puntos según lo dentada que sea
        cada curva, porque una lisa conserva los dos extremos de cada tramo y
        una quebrada los solapa. Sobre el mismo periodo, decimar por separado
        daba 1476 puntos contra 2000.

    Se decima una sola serie —la principal— y las demás se muestrean en sus
    instantes. Así comparten eje y el crosshair compara la misma fecha en todas.

    EL LARGO CORTO ES EL CASO PELIGROSO, NO UN "MENOS DATOS"
        Si la serie muestreada no cubre alguna marca —típicamente porque
        empieza después de la primera—, `ffill` no tiene de dónde arrastrar
        un valor para esa marca. La tentación es devolver lo que sí se pudo
        alinear, más corto que `marcas`. Pero el gráfico empareja por
        posición, no por fecha: no distingue una lista corta de una
        alineada, así que dibujaría la referencia contra fechas que no son
        las suyas sin que nada lo avise. No era hipotético — 5 de 682 fichas
        publicadas tenían justo ese defecto. Por eso, si no se puede cubrir
        CADA marca, la función devuelve `[]` entero: sin comparación es
        mejor que con una falsa.

    NO SE RELLENA HACIA ATRÁS
        Dentro del rango que la serie sí cubre, `ffill` sigue arrastrando el
        último valor conocido hacia marcas posteriores — eso no cambia.
        Pero nunca se completa hacia atrás: inventar un valor de comprar y
        mantener anterior a que existan datos de mercado sería un número
        fabricado en una curva cuyo único trabajo es ser la base honesta de
        comparación.
    """
    if not marcas or serie.empty:
        return []
    instantes = pd.to_datetime([m["t"] for m in marcas])
    alineada = serie.reindex(instantes, method="ffill")
    if alineada.isna().any():
        return []
    alineada = alineada / float(alineada.iloc[0])
    return [{"t": t.isoformat(), "v": float(v)} for t, v in alineada.items()]
