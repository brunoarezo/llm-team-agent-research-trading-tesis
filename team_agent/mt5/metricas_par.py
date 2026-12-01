"""Las nueve métricas de un par, calculadas desde sus aperturas.

Fuente: decisions/0059, 0098 (ganar es la suma de las dos patas) y el diseño
`docs/superpowers/specs/2026-09-07-pares-en-mt5-design.md`.

POR QUÉ NO SIRVE `metricas.py`
    Construye la curva de equity con los cierres de UN instrumento. Un par
    necesita efectivo más DOS posiciones, cada una valorada con el cierre de su
    propio marco, y una de ellas es corta.

    `metricas.py` no se toca: lo usan los 35 ports de un instrumento.

LA PATA CORTA APORTA EFECTIVO AL ABRIR
    Es el signo que hay que cuidar. Abrir un corto de `tamano` unidades a
    `precio` **aumenta** el efectivo en `tamano * precio * (1 - coste)` y deja
    una posición negativa; cerrarlo lo devuelve. Con el signo invertido la curva
    se dispara y el drawdown sale absurdo, con las mismas operaciones.

    `test_la_pata_corta_aporta_efectivo_al_abrir` lo fija: con las dos patas al
    mismo precio y sin movimiento, la equity no se mueve.

EL TAMAÑO VIENE DADO, NO SE DECIDE AQUÍ
    Cada `Pata` trae su `tamano` de los registros del motor. El reparto real
    —corta al 50% de la equity, larga al 75%— es cosa del arnés de MQL5, que sí
    tiene que reproducirlo (decisions/0105).

LAS FÓRMULAS SON LAS MISMAS
    Sharpe, Sortino, Calmar, drawdown y retorno salen de los retornos por barra
    de la curva, con la anualización de VectorBT. Win rate, profit factor y
    expectancy salen del P&L **por apertura**, no por apunte.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from team_agent.mt5.conciliar_par import Apertura, Pata
from team_agent.mt5.metricas import CAPITAL_INICIAL, Metricas, _ANIO, _FREQ


def _pnl_pata(pata: Pata, fees: float) -> float:
    """Resultado neto de una pata, con el coste por lado en las dos puntas."""
    if pata.precio_salida is None:
        return float("nan")
    if pata.direccion == "largo":
        pagado = pata.tamano * pata.precio_entrada * (1.0 + fees)
        cobrado = pata.tamano * pata.precio_salida * (1.0 - fees)
        return cobrado - pagado
    # Corta: se cobra al abrir y se paga al cerrar.
    cobrado = pata.tamano * pata.precio_entrada * (1.0 - fees)
    pagado = pata.tamano * pata.precio_salida * (1.0 + fees)
    return cobrado - pagado


def pnl_apertura(apertura: Apertura, fees_a: float, fees_b: float) -> float:
    """La suma de las dos patas. Ganar es que esto sea positivo (0098)."""
    return _pnl_pata(apertura.pata_a, fees_a) + _pnl_pata(apertura.pata_b, fees_b)


def curva_equity_par(
    aperturas: list[Apertura],
    ohlcv_a: pd.DataFrame,
    ohlcv_b: pd.DataFrame,
    fees_a: float,
    fees_b: float,
    capital_inicial: float = CAPITAL_INICIAL,
) -> pd.Series:
    """Equity barra a barra: efectivo más las dos posiciones valoradas."""
    if not ohlcv_a.index.equals(ohlcv_b.index):
        raise ValueError(
            "los dos marcos deben venir alineados al mismo índice: "
            f"{len(ohlcv_a)} frente a {len(ohlcv_b)} barras"
        )

    entradas: dict[pd.Timestamp, list[Apertura]] = {}
    salidas: dict[pd.Timestamp, list[Apertura]] = {}
    for ap in aperturas:
        entradas.setdefault(ap.barra_ejecucion_entrada, []).append(ap)
        if ap.barra_ejecucion_salida is not None:
            salidas.setdefault(ap.barra_ejecucion_salida, []).append(ap)

    efectivo = capital_inicial
    pos_a = 0.0
    pos_b = 0.0

    cierres_a = ohlcv_a["close"].to_numpy(dtype=float)
    cierres_b = ohlcv_b["close"].to_numpy(dtype=float)
    valores = np.empty(len(ohlcv_a), dtype=float)

    def _abrir(p: Pata, fees: float) -> float:
        """Devuelve el cambio de posición y ajusta el efectivo."""
        nonlocal efectivo
        if p.direccion == "largo":
            efectivo -= p.tamano * p.precio_entrada * (1.0 + fees)
            return p.tamano
        efectivo += p.tamano * p.precio_entrada * (1.0 - fees)
        return -p.tamano

    def _cerrar(p: Pata, fees: float) -> float:
        nonlocal efectivo
        if p.precio_salida is None:
            return 0.0
        if p.direccion == "largo":
            efectivo += p.tamano * p.precio_salida * (1.0 - fees)
            return -p.tamano
        efectivo -= p.tamano * p.precio_salida * (1.0 + fees)
        return p.tamano

    for i, barra in enumerate(ohlcv_a.index):
        # Las salidas primero: liberan el efectivo que una entrada de la misma
        # barra podría necesitar.
        for ap in salidas.get(barra, ()):
            pos_a += _cerrar(ap.pata_a, fees_a)
            pos_b += _cerrar(ap.pata_b, fees_b)
        for ap in entradas.get(barra, ()):
            pos_a += _abrir(ap.pata_a, fees_a)
            pos_b += _abrir(ap.pata_b, fees_b)

        valores[i] = efectivo + pos_a * cierres_a[i] + pos_b * cierres_b[i]

    return pd.Series(valores / capital_inicial, index=ohlcv_a.index)


def calcular_par(
    aperturas: list[Apertura],
    ohlcv_a: pd.DataFrame,
    ohlcv_b: pd.DataFrame,
    timeframe: str,
    fees_a: float,
    fees_b: float,
    capital_inicial: float = CAPITAL_INICIAL,
) -> Metricas:
    """Las nueve métricas del `BacktestResult` de engine.py, para un par."""
    if timeframe not in _FREQ:
        raise ValueError(f"Timeframe no soportado: {timeframe!r}. Usar {tuple(_FREQ)}.")

    cerradas = [ap for ap in aperturas if ap.barra_ejecucion_salida is not None]
    n = len(cerradas)
    if n == 0:
        return Metricas(0, *(float("nan"),) * 4, 0.0, *(float("nan"),) * 3)

    curva = curva_equity_par(aperturas, ohlcv_a, ohlcv_b,
                             fees_a, fees_b, capital_inicial)
    retornos = pd.concat([pd.Series([1.0]), curva]).pct_change().dropna()

    total_return = float(curva.iloc[-1] - 1.0)
    max_dd = float((curva / curva.cummax() - 1.0).min())

    por_anio = _ANIO / pd.Timedelta(_FREQ[timeframe])
    media = float(retornos.mean())
    desvio = float(retornos.std(ddof=1))
    bajista = float(np.sqrt(np.mean(np.minimum(retornos.to_numpy(), 0.0) ** 2)))

    sharpe = media / desvio * np.sqrt(por_anio) if desvio > 0 else float("nan")
    sortino = media / bajista * np.sqrt(por_anio) if bajista > 0 else float("nan")

    anios = len(retornos) / por_anio
    anualizado = (1.0 + total_return) ** (1.0 / anios) - 1.0 if anios > 0 else float("nan")
    calmar = anualizado / abs(max_dd) if max_dd < 0 else float("nan")

    # Por APERTURA, no por apunte: la suma de las dos patas (decisions/0098).
    resultados = np.array([pnl_apertura(ap, fees_a, fees_b) for ap in cerradas],
                          dtype=float)
    ganadoras = resultados[resultados > 0]
    perdidas = float(-resultados[resultados < 0].sum())

    return Metricas(
        n_trades=n,
        sharpe_ratio=float(sharpe),
        sortino_ratio=float(sortino),
        calmar_ratio=float(calmar),
        max_drawdown=max_dd,
        total_return=total_return,
        win_rate=len(ganadoras) / n,
        profit_factor=float(ganadoras.sum()) / perdidas if perdidas > 0 else float("inf"),
        expectancy=float(resultados.mean()),
    )


def normalizar_al_capital_base_par(
    aperturas: list[Apertura], deposito: float
) -> list[Apertura]:
    """Reescala los tamaños de MT5 al capital inicial de VectorBT.

    Igual que `metricas.normalizar_al_capital_base`, y por lo mismo: MT5 no
    puede correr con un depósito de 100 —el lote redondearía a cero—, así que
    corre con uno realista y aquí se deshace la escala.

    Las razones son invariantes de escala; el `expectancy` no. Sin esto saldría
    mil veces el de Python y parecería otra estrategia.

    **Se escalan las DOS patas por el mismo factor.** Escalar una sola
    cambiaría la razón entre ellas, que es justo lo que decisions/0105 dejó
    fijado en 50/75.
    """
    if deposito <= 0:
        raise ValueError(f"el depósito debe ser positivo, es {deposito}")
    factor = CAPITAL_INICIAL / deposito

    def _escalar(p: Pata) -> Pata:
        return Pata(**{**p.__dict__, "tamano": p.tamano * factor})

    return [
        Apertura(**{**ap.__dict__,
                    "pata_a": _escalar(ap.pata_a),
                    "pata_b": _escalar(ap.pata_b)})
        for ap in aperturas
    ]
