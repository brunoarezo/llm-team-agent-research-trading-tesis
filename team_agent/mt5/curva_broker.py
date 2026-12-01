"""La curva de la etapa 2 tal como la vio MT5, con swap y comisión.

Fuente: decisions/0113.

POR QUÉ EXISTE ESTE MÓDULO
    `metricas.py` y `metricas_par.py` reconstruyen el P&L desde los precios.
    Eso vale para la etapa 1 —sus símbolos se siembran con swap cero y spread
    cero, así que el precio es todo lo que hay— y no vale para la etapa 2.

    Medido en `PAIR_audjpy-gbpjpy_4h_eb7f136f`: el P&L reconstruido desde los
    precios da +36% mientras la cuenta de MT5 creció un **+244%**. La diferencia
    es el carry de ocho años en cruces de yen. Reconstruirlo era imposible: el
    swap no está en los precios.

    Ahora el arnés escribe `resultado` —`DEAL_PROFIT + DEAL_SWAP +
    DEAL_COMMISSION` de los dos deals, en divisa de cuenta— y aquí se acumula.

ES UNA CURVA DE BALANCE, NO DE EQUITY
    Solo se conoce el resultado REALIZADO, en la barra en que la operación se
    cierra. Una posición que se hundió y recuperó antes de cerrar no deja rastro,
    así que **la caída máxima que sale de aquí es menor o igual que la real**.

    Se prefiere decirlo a esconderlo: MT5 publica las dos en su informe y la de
    equity es siempre la mayor. Al citar el drawdown de la etapa 2 hay que
    llamarlo de balance.

NO SUSTITUYE A NADA
    La etapa 1 y las 74 verificaciones siguen usando `metricas.py` sin cambios.
    Este módulo solo añade la lectura del bróker.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from team_agent.mt5.metricas import _ANIO, _FREQ


@dataclass(frozen=True)
class Cierre:
    """Un resultado realizado, en divisa de cuenta, y la barra donde cayó.

    Un par produce DOS por operación, una por pata: se suman al acumular, que
    es exactamente lo que hace la cuenta.
    """

    barra: pd.Timestamp
    beneficio: float          # el P&L del precio: lo que la señal produjo
    swap: float = 0.0         # la financiación: lo que el bróker cobró o pagó
    comision: float = 0.0

    @property
    def resultado(self) -> float:
        """Lo que de verdad entró en la cuenta."""
        return self.beneficio + self.swap + self.comision


@dataclass(frozen=True)
class ResumenBroker:
    n_trades: int
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    profit_factor: float
    expectancy: float


def curva_broker(cierres: list[Cierre], indice: pd.DatetimeIndex,
                 deposito: float) -> pd.Series:
    """Balance normalizado a 1,0, barra a barra."""
    if deposito <= 0:
        raise ValueError(f"el depósito debe ser positivo, es {deposito}")

    acumulado = pd.Series(0.0, index=indice)
    for c in cierres:
        barra = pd.Timestamp(c.barra)
        if barra not in acumulado.index:
            # Descartarlo daría una curva que no cuadra con las operaciones, y
            # el descuadre no se vería: es el error de decisions/0104.
            raise ValueError(
                f"el cierre de {barra} cae fuera del índice "
                f"({indice[0]} .. {indice[-1]})")
        acumulado.loc[barra] += c.resultado

    return 1.0 + acumulado.cumsum() / deposito


def resumen_broker(cierres: list[Cierre], indice: pd.DatetimeIndex,
                   timeframe: str, deposito: float) -> ResumenBroker:
    """Las métricas que la curva de balance sí puede sostener.

    NO se devuelven Sortino ni Calmar: los dos dependen de la forma de la caída
    entre operaciones, y una curva escalonada no la tiene. Publicar un número
    que parece comparable con el de la etapa 1 sin serlo es peor que no darlo.
    """
    if timeframe not in _FREQ:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}.")

    curva = curva_broker(cierres, indice, deposito)
    total_return = float(curva.iloc[-1] - 1.0)
    max_dd = float((curva / curva.cummax() - 1.0).min())

    if not cierres:
        return ResumenBroker(0, total_return, max_dd, float("nan"),
                             0.0, float("nan"), float("nan"))

    # Por OPERACIÓN: las patas de un par que cierran en la misma barra son una.
    por_barra = {}
    for c in cierres:
        por_barra[pd.Timestamp(c.barra)] = por_barra.get(pd.Timestamp(c.barra), 0.0) + c.resultado
    res = np.array(list(por_barra.values()), dtype=float)

    retornos = curva.pct_change().dropna()
    por_anio = _ANIO / pd.Timedelta(_FREQ[timeframe])
    desvio = float(retornos.std(ddof=1))
    sharpe = (float(retornos.mean()) / desvio * np.sqrt(por_anio)
              if desvio > 0 else float("nan"))

    ganadoras = res[res > 0]
    perdidas = float(-res[res < 0].sum())

    return ResumenBroker(
        n_trades=len(res),
        total_return=total_return,
        max_drawdown=max_dd,
        sharpe_ratio=float(sharpe),
        win_rate=len(ganadoras) / len(res),
        profit_factor=(float(ganadoras.sum()) / perdidas
                       if perdidas > 0 else float("inf")),
        # En unidades del capital base, como el resto: comparable con el
        # `expectancy` de la etapa 1 solo tras normalizar por el depósito.
        expectancy=float(res.mean()) / deposito * 100.0,
    )


# Cuánto puede alejarse el beneficio que reporta MT5 del que implica el
# movimiento de precio por el nocional. Se deja ancho a propósito: el tipo de
# cambio se mueve durante el periodo y el nocional se calcula con el de hoy,
# lo que ya justifica un factor de ~1,4 en los cruces de yen.
RATIO_MIN, RATIO_MAX = 0.5, 3.0
# Si más de esta fracción se sale de la banda, el dato NO se usa.
TOLERANCIA_DESVIADAS = 0.20


def cierres_desde_csv(tabla: pd.DataFrame,
                      valor_por_lote: dict[str, float] | None = None
                      ) -> list[Cierre]:
    """Lee las filas del arnés que traen el beneficio realizado.

    Las operaciones sin barra de salida no aportan: no se cerraron, así que su
    resultado no se realizó.

    LA COMPROBACIÓN QUE HAY QUE HACER ANTES DE PUBLICAR NADA
        El beneficio lo lee el arnés de `HistoryDealGetDouble(DEAL_PROFIT)`, y
        en la primera implementación salía mal en el **83% de las filas** —a
        cero, o con el signo cambiado— sin dar ningún error: solo 2018 cuadraba.
        Un número así llega a un gráfico y parece un resultado.

        Con `valor_por_lote` —el `tick_value/tick_size` de cada símbolo— se
        contrasta cada fila contra lo que implica su movimiento de precio. Si
        más de un 20% se sale de la banda, se devuelve lista vacía: **sin dato
        es mejor que con un dato falso**, y aguas abajo eso apaga la curva del
        bróker en vez de dibujar una mentira.

        Sin `valor_por_lote` no se comprueba nada y se confía en el archivo, que
        es lo que hace un test con datos sintéticos.
    """
    if "beneficio" not in tabla.columns:
        return []
    if valor_por_lote and not _cuadra(tabla, valor_por_lote):
        return []
    salida = []
    for r in tabla.itertuples():
        barra = getattr(r, "barra_ejecucion_salida", None)
        if barra is None or pd.isna(barra):
            continue
        salida.append(Cierre(pd.Timestamp(barra), float(r.beneficio),
                             float(getattr(r, "swap", 0.0) or 0.0),
                             float(getattr(r, "comision", 0.0) or 0.0)))
    return salida


def _cuadra(tabla: pd.DataFrame, valor_por_lote: dict[str, float]) -> bool:
    """¿El beneficio reportado concuerda con el movimiento de precio?"""
    filas = tabla.dropna(subset=["precio_salida", "precio_entrada"])
    filas = filas[(filas["precio_entrada"] > 0) & (filas["precio_salida"] > 0)]
    if filas.empty:
        return True
    signo = filas["direccion"].map({"largo": 1.0, "corto": -1.0}).fillna(0.0)
    mov = (filas["precio_salida"] / filas["precio_entrada"] - 1.0) * signo
    # El CSV de un instrumento NO lleva columna `simbolo`: toda la corrida es
    # el mismo. El de par sí, porque cada fila es una pata distinta.
    if "simbolo" in filas.columns:
        unidad = filas["simbolo"].map(valor_por_lote)
    elif len(valor_por_lote) == 1:
        unidad = pd.Series(next(iter(valor_por_lote.values())), index=filas.index)
    else:
        # Varios símbolos y ninguna columna que diga cuál es cuál: no se puede
        # comprobar, y afirmar que cuadra sería peor que no comprobar.
        return False
    esperado = filas["lotes"] * unidad * filas["precio_entrada"] * mov
    ratio = filas["beneficio"] / esperado.replace(0.0, np.nan)
    fuera = (~ratio.between(RATIO_MIN, RATIO_MAX)) | ratio.isna()
    return float(fuera.mean()) <= TOLERANCIA_DESVIADAS


def descomposicion(cierres: list[Cierre], deposito: float) -> dict[str, float]:
    """Cuánto del resultado es señal, cuánto financiación y cuánto comisión.

    Es la pregunta que la columna única no dejaba responder: si el retorno de un
    par viene del spread que dice explotar o de mantener yenes cortos ocho años.
    En fracción del depósito, sin componer — para componer está la curva.
    """
    if deposito <= 0:
        raise ValueError(f"el depósito debe ser positivo, es {deposito}")
    return {
        "beneficio": sum(c.beneficio for c in cierres) / deposito,
        "swap": sum(c.swap for c in cierres) / deposito,
        "comision": sum(c.comision for c in cierres) / deposito,
        "total": sum(c.resultado for c in cierres) / deposito,
    }
