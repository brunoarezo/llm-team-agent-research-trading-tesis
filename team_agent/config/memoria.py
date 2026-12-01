"""Modos de memoria del equipo: el eje que el ablation manipula.

QUÉ RESUELVE
    La curva de aprendizaje del piloto es plana en veintiuna sesiones
    (decisions/0077), y con la memoria siempre encendida no se puede saber si
    eso se debe a la memoria o al diseño de la tarea. El ablation *sin Team
    Memory* que pide `bibliografía/estructura-optima-team-agent.md` necesita
    poder apagarla, y hoy no hay por dónde.

POR QUÉ UN MODO Y NO UN `if` SUELTO
    Apagar la memoria a mano en el runner deja el experimento sin registro de
    en qué condición corrió cada sesión. El modo se estampa en la base junto al
    resto, así que una sesión sin memoria es distinguible de una con memoria
    para siempre, igual que `config_sha` distingue los umbrales (decisions/0017).

QUÉ ES CADA MODO
    `completa`
        El comportamiento de las veintiuna sesiones corridas hasta hoy: vetos y
        reglas de diseño llegan al Researcher, y el aprendiz escribe reglas
        nuevas al cerrar. Es la condición de referencia.

    `sin_memoria`
        El brazo de control del ablation. La memoria se persiste igual —hace
        falta para el portfolio y para las métricas— pero **no llega a ningún
        prompt** y el aprendiz no corre. Cada sesión empieza de cero en lo que
        respecta a lo aprendido.

    `solo_vetos`
        Los `VetoRecord` llegan al Researcher, las reglas de diseño no. Separa
        las dos mitades de la memoria: 32 de las 40 reglas actuales son de tipo
        `sterile`, así que si el aporte estuviera en los vetos y no en las
        reglas, este modo lo mostraría y `sin_memoria` no.

    `curada_por_el_modelo`
        La curación deja de ser determinista: el propio equipo decide qué
        conserva, al estilo de los votos de ExpeL (arXiv 2308.10144). Cambia lo
        que el experimento aísla —la diferencia entre equipos pasa a incluir
        cómo cada uno cura su conocimiento, no solo cómo genera ideas—, y por eso
        es un modo declarado y no el comportamiento por defecto: así se puede
        medir cuánto de la diferencia viene de ahí en vez de suponerlo.
        Sin implementar todavía; el modo existe para que el brazo esté nombrado.

    `v2`
        La memoria que además DIRIGE (decisions/0148, 0149, 0150). Todo lo de
        `completa` más tres cosas: el mapa de terreno llega al Researcher, al
        Aprendiz y al Mejorador; el Mejorador recibe las reglas que alcanzan
        sus casos; y la memoria normativa se descongela —la regla nueva siempre
        entra, con un cupo protegido de recientes, y sale primero la que lleva
        treinta sesiones sin un solo envío en su ámbito.

        No cambia `config_sha`: ninguno de los tres cambia un umbral ni un
        gate. Queda estampado en `sessions.memory_mode`, que es la misma
        separación de 0078.

    `solo_terreno`
        El brazo de ablación del mapa. Se ve el terreno y NADA más: ni vetos,
        ni reglas, ni aprendiz. Si el aporte estuviera en la señal dirigida y
        no en la normativa, este brazo lo mostraría y `completa` no.
"""
from __future__ import annotations

from typing import Literal

ModoMemoria = Literal["completa", "sin_memoria", "solo_vetos", "curada_por_el_modelo",
                      "v2", "solo_terreno"]

MODO_POR_DEFECTO: ModoMemoria = "completa"

MODOS: tuple[ModoMemoria, ...] = (
    "completa", "sin_memoria", "solo_vetos", "curada_por_el_modelo",
    "v2", "solo_terreno")

# Los que ya se pueden correr. `curada_por_el_modelo` está declarado pero no
# implementado: dejarlo elegible daría corridas que se creen de un brazo y son
# de otro.
MODOS_EJECUTABLES: tuple[ModoMemoria, ...] = (
    "completa", "sin_memoria", "solo_vetos", "v2", "solo_terreno")

# Los brazos que incluyen la memoria normativa completa. Se nombra aparte
# porque cinco funciones lo preguntan y una lista repetida cinco veces es una
# lista que se desincroniza.
_CON_NORMATIVA: tuple[ModoMemoria, ...] = ("completa", "curada_por_el_modelo", "v2")


def validar(modo: str) -> ModoMemoria:
    if modo not in MODOS:
        raise ValueError(f"modo de memoria desconocido: {modo!r}. Usar {MODOS}")
    if modo not in MODOS_EJECUTABLES:
        raise NotImplementedError(
            f"el modo {modo!r} está declarado pero no implementado; "
            f"ejecutables: {MODOS_EJECUTABLES}")
    return modo  # type: ignore[return-value]


def ve_reglas(modo: ModoMemoria) -> bool:
    """¿El Researcher recibe las reglas de diseño?"""
    return modo in _CON_NORMATIVA


def ve_vetos(modo: ModoMemoria) -> bool:
    """¿El Researcher recibe los vetos como contexto de solo lectura?"""
    return modo in _CON_NORMATIVA + ("solo_vetos",)


def aprende(modo: ModoMemoria) -> bool:
    """¿Corre el rol que generaliza los fracasos en reglas?"""
    return modo in _CON_NORMATIVA


def ve_terreno(modo: ModoMemoria) -> bool:
    """¿Llega el mapa de terreno a quien propone?

    Es la señal DIRIGIDA: recuentos agregados de lo ya enviado, con aprobadas y
    etapa de muerte. Extensión explícita de decisions/0056 y el eje que
    `solo_terreno` aísla (decisions/0148).
    """
    return modo in ("v2", "solo_terreno")


def desalojo_por_cobertura(modo: ModoMemoria) -> bool:
    """¿La regla nueva siempre entra, y sale antes la dormida que la débil?

    Solo en `v2`. En `completa` el criterio tiene que seguir siendo el de 0078
    byte a byte: las 233 sesiones ya corridas son su cola de comparación
    (decisions/0149).
    """
    return modo == "v2"


def mejorador_ve_memoria(modo: ModoMemoria) -> bool:
    """¿El rol de mejora recibe reglas y terreno?

    Aprueba el 1,9 % contra el 4,7 % del Researcher, y la diferencia más
    visible entre los dos es que uno ve la memoria y el otro no
    (decisions/0150).
    """
    return modo == "v2"
