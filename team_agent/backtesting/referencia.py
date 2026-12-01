"""Comparación contra la alternativa trivial: comprar y no hacer nada.

POR QUÉ EXISTE
    Dos estrategias llegaron a los gates con Sharpe fuera de muestra de 1,13 y
    1,35, meseta del 96% y todos los vecinos aguantando. Pasaban todo. Medido
    después:

        estrategia          +79,7%  Sharpe 1,13
        comprar y mantener +143,6%  Sharpe 1,63

    Estaban **dentro del mercado el 100% del tiempo** y rendían peor que no
    hacer nada. Su "edge" era la subida del oro menos la fricción de entrar y
    salir (decisions/0039).

    Ninguno de los seis gates podía verlo. Todos miden la serie de la estrategia
    contra sí misma —su dispersión, su meseta, su degradación con costes— y
    ninguno la mide contra **la alternativa de no tener estrategia**.

QUÉ SE MIDE, Y POR QUÉ ESTAS DOS COSAS
    - **Tiempo en mercado**: una estrategia comprada el 100% del tiempo no está
      seleccionando momentos, está manteniendo. El dato por sí solo ya delata
      el caso.
    - **Exceso sobre comprar y mantener**: la pregunta que importa no es si gana
      dinero, sino si gana más que la alternativa trivial. Un Sharpe de 1,35 que
      pierde contra el activo subyacente es beta con comisiones.

NO VETA, SE REGISTRA
    Batir a comprar y mantener no es requisito de una estrategia individual: una
    con Sharpe menor pero poco correlacionada puede mejorar el portfolio, y ese
    juicio le toca al Portfolio Creator con el HRP, no a un gate por estrategia.

    Lo que sí se hace es ponerlo delante del Challenger y del Evaluator, que es
    justo lo que faltaba: tenían que dictaminar sobre el edge sin saber qué
    habría pasado sin hacer nada.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Barras por año, para anualizar. Misma tabla que el Deflated Sharpe.
from team_agent.backtesting.deflated_sharpe import PERIODS_PER_YEAR


@dataclass(frozen=True)
class ContrasteConReferencia:
    """Cómo queda la estrategia frente a comprar y mantener el mismo activo."""

    tiempo_en_mercado: float          # fracción de barras con posición abierta
    retorno_estrategia: float
    retorno_referencia: float
    sharpe_estrategia: float
    sharpe_referencia: float
    dd_estrategia: float = 0.0        # caída máxima, negativa
    dd_referencia: float = 0.0

    @property
    def sharpe_sin_habilidad(self) -> float:
        """Sharpe que lograría entrar y salir AL AZAR con la misma exposición.

        Es la referencia justa, y no el Sharpe completo del activo.

        Una estrategia dentro del mercado una fracción `f` del tiempo acumula
        `f` veces el retorno pero solo `f` veces la varianza, así que su
        desviación típica crece con `√f`. El Sharpe de entrar al azar es
        entonces **√f veces** el del activo, no el del activo entero.

        Consecuencia: exigirle a una estrategia con 52% de exposición el Sharpe
        completo de comprar y mantener es pedirle habilidad positiva solo para
        empatar. Con `f = 0,52` el listón sin habilidad es `0,72 × Sharpe`, no
        `1,00 ×` (decisions/0045).

        Es el modelo nulo: supone que las entradas no están correlacionadas con
        los retornos, que es justo lo que significa "sin habilidad". Con `f = 1`
        se reduce a comprar y mantener.
        """
        return (self.tiempo_en_mercado ** 0.5) * self.sharpe_referencia

    @property
    def exceso_sharpe(self) -> float:
        """Frente a entrar al azar con la misma exposición."""
        return self.sharpe_estrategia - self.sharpe_sin_habilidad

    @property
    def exceso_sobre_comprar_y_mantener(self) -> float:
        """Frente al activo entero. Se conserva porque responde otra pregunta:
        si conviene tener la estrategia EN LUGAR del activo, con todo el
        capital. El exceso ajustado responde si hay habilidad."""
        return self.sharpe_estrategia - self.sharpe_referencia

    @property
    def bate_a_la_referencia(self) -> bool:
        return self.exceso_sharpe > 0

    @property
    def reduce_la_caida(self) -> bool:
        """Aguantar menos caída es la otra forma de aportar.

        Una estrategia con menos retorno pero mucha menos caída máxima puede
        ser preferible, y el Sharpe por sí solo no lo distingue: castiga la
        volatilidad al alza igual que la de bajada.
        """
        return self.dd_estrategia > self.dd_referencia

    @property
    def es_practicamente_comprar_y_mantener(self) -> bool:
        """Comprada casi siempre y sin superar al azar con esa exposición.

        No es un veto, es una etiqueta: describe una estrategia que no está
        eligiendo momentos y encima cobra la fricción de intentarlo.
        """
        return self.tiempo_en_mercado > 0.90 and not self.bate_a_la_referencia


def _caida_maxima(retornos: pd.Series) -> float:
    """Peor caída desde un máximo previo. Negativa."""
    if not len(retornos):
        return 0.0
    eq = (1 + retornos).cumprod()
    return float((eq / eq.cummax() - 1).min())


def _sharpe(retornos: pd.Series, timeframe: str) -> float:
    if len(retornos) < 2 or retornos.std() == 0:
        return 0.0
    barras = PERIODS_PER_YEAR.get(timeframe)
    factor = np.sqrt(barras) if barras else 1.0
    return float(retornos.mean() / retornos.std() * factor)


def tiempo_en_mercado(entries: pd.Series, exits: pd.Series) -> float:
    """Fracción de barras con una posición abierta.

    Se reconstruye la posición a partir de las señales en lugar de leerla del
    portfolio para que la medida no dependa del motor de backtesting.
    """
    if not len(entries):
        return 0.0
    pos = pd.Series(np.nan, index=entries.index)
    pos[entries.astype(bool)] = 1.0
    pos[exits.astype(bool) & ~entries.astype(bool)] = 0.0
    return float(pos.ffill().fillna(0.0).mean())


def contrastar(
    ohlcv: pd.DataFrame,
    retornos_estrategia: pd.Series,
    entries: pd.Series,
    exits: pd.Series,
    timeframe: str,
) -> ContrasteConReferencia:
    """Compara la estrategia con comprar y mantener el mismo activo y periodo."""
    ref = ohlcv["close"].pct_change().dropna()
    precio = ohlcv["close"]

    return ContrasteConReferencia(
        tiempo_en_mercado=tiempo_en_mercado(entries, exits),
        retorno_estrategia=float((1 + retornos_estrategia).prod() - 1)
        if len(retornos_estrategia) else 0.0,
        retorno_referencia=float(precio.iloc[-1] / precio.iloc[0] - 1)
        if len(precio) > 1 else 0.0,
        sharpe_estrategia=_sharpe(retornos_estrategia, timeframe),
        sharpe_referencia=_sharpe(ref, timeframe),
        dd_estrategia=_caida_maxima(retornos_estrategia),
        dd_referencia=_caida_maxima(ref),
    )


def contrastar_par(
    ohlcv_a: pd.DataFrame,
    ohlcv_b: pd.DataFrame,
    retornos_estrategia: pd.Series,
    entradas: pd.Series,
    salidas: pd.Series,
    timeframe: str,
) -> ContrasteConReferencia:
    """Contrasta un par contra **la cartera 50/50 de sus dos patas en largo**.

    Para una estrategia de un instrumento la alternativa trivial es comprarlo y
    esperar. Para un par hay dos candidatas y la elección importa:

    - **Cero.** Un par bien construido es aproximadamente neutral al mercado,
      así que "no hacer nada" rinde cero. Pero entonces cualquier estrategia con
      retorno positivo "bate" a la referencia y el contraste no filtra nada.
    - **La cartera 50/50 de las dos patas compradas.** Es lo que se puede tener
      con esos mismos dos instrumentos sin ninguna señal, con el mismo capital.
      Exige que la estrategia justifique operar en vez de simplemente estar.

    Se elige la segunda: la primera convierte el gate en un trámite.

    La consecuencia se asume: en un mercado alcista la referencia es exigente y
    un par neutral quedará por debajo. Eso **no lo descalifica** —el gate no
    veta (decisions/0039)— pero el número lo dice, y con él el Challenger y el
    Evaluator pueden juzgar si la neutralidad compensa el retorno cedido.
    """
    ref = (
        ohlcv_a["close"].pct_change().fillna(0.0)
        + ohlcv_b["close"].pct_change().fillna(0.0)
    ) / 2

    return ContrasteConReferencia(
        tiempo_en_mercado=tiempo_en_mercado(entradas, salidas),
        retorno_estrategia=float((1 + retornos_estrategia).prod() - 1)
        if len(retornos_estrategia) else 0.0,
        retorno_referencia=float((1 + ref).prod() - 1),
        sharpe_estrategia=_sharpe(retornos_estrategia, timeframe),
        sharpe_referencia=_sharpe(ref, timeframe),
        dd_estrategia=_caida_maxima(retornos_estrategia),
        dd_referencia=_caida_maxima(ref),
    )
