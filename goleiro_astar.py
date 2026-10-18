"""Prova de conceito de interceptacao do goleiro usando busca A*."""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field

import pygame


Position = tuple[float, float]
Velocity = tuple[float, float]
State = tuple[Position, Velocity, float, Position, Velocity]

GAMMA = 0.94
V_MAX_GOLEIRO = 1.05
ALCANCE_CATCH = 1.2
ESTAMINA_INICIAL = 8000.0
CUSTO_DASH = 100.0

X_MIN, X_MAX = -52.5, -36.0
Y_MIN, Y_MAX = -10.0, 10.0

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 850
FIELD_RECT = pygame.Rect(160, 112, 528, 640)
HUD_RECT = pygame.Rect(740, 112, 484, 640)

COLOR_BACKGROUND = (20, 28, 31)
COLOR_PANEL = (31, 41, 43)
COLOR_FIELD = (35, 91, 62)
COLOR_FIELD_LINE = (196, 220, 190)
COLOR_TEXT = (234, 239, 224)
COLOR_MUTED = (158, 177, 163)
COLOR_KEEPER = (80, 192, 235)
COLOR_BALL = (248, 147, 70)
COLOR_BALL_PATH = (247, 191, 112)
COLOR_PLAN = (240, 220, 114)
COLOR_EXECUTED = (95, 218, 160)

# Direcoes unitarias: cada dash desloca no maximo V_MAX_GOLEIRO metros/ciclo.
RAIZES_DIRECOES: tuple[tuple[str, float, float], ...] = (
    ("norte", 0.0, 1.0),
    ("nordeste", 1.0, 1.0),
    ("leste", 1.0, 0.0),
    ("sudeste", 1.0, -1.0),
    ("sul", 0.0, -1.0),
    ("sudoeste", -1.0, -1.0),
    ("oeste", -1.0, 0.0),
    ("noroeste", -1.0, 1.0),
)


@dataclass(slots=True)
class No:
    """No da arvore de busca, com os seis campos especificados no projeto."""

    estado: State
    pai: No | None
    acao: str
    profundidade: int
    g: int
    h: float
    f: float = field(init=False)

    def __post_init__(self) -> None:
        self.f = self.g + self.h


def distancia(a: Position, b: Position) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dentro_da_grande_area(posicao: Position) -> bool:
    x, y = posicao
    return X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX


def posicao_bola_no_ciclo(
    posicao_inicial: Position,
    velocidade_inicial: Velocity,
    ciclo: int,
    gamma: float = GAMMA,
) -> Position:
    """Aplica P(k) = P(0) + V(0) * sum(gamma**i), para i=1..k."""
    soma_atrito = sum(gamma**i for i in range(1, ciclo + 1))
    return (
        posicao_inicial[0] + velocidade_inicial[0] * soma_atrito,
        posicao_inicial[1] + velocidade_inicial[1] * soma_atrito,
    )


def velocidade_bola_no_ciclo(velocidade_inicial: Velocity, ciclo: int) -> Velocity:
    return (
        velocidade_inicial[0] * GAMMA**ciclo,
        velocidade_inicial[1] * GAMMA**ciclo,
    )


def calcular_interseccao(
    posicao_goleiro: Position,
    posicao_bola: Position,
    velocidade_bola: Velocity,
    v_max_goleiro: float,
    gamma: float = GAMMA,
    limite_ciclos: int = 10000,
) -> tuple[int, Position]:
    """Encontra o menor k >= 1 que satisfaz a viabilidade fisica solicitada."""
    if v_max_goleiro <= 0:
        raise ValueError("v_max_goleiro deve ser positivo")

    for ciclo in range(1, limite_ciclos + 1):
        posicao_projetada = posicao_bola_no_ciclo(
            posicao_bola, velocidade_bola, ciclo, gamma
        )
        ciclos_necessarios = math.ceil(
            distancia(posicao_goleiro, posicao_projetada) / v_max_goleiro
        )
        if ciclos_necessarios <= ciclo:
            return ciclo, posicao_projetada

    raise RuntimeError(
        f"Nao foi encontrada interseccao viavel em {limite_ciclos} ciclos"
    )


def heuristica(posicao_goleiro: Position, interseccao: Position) -> float:
    """h(x) em ciclos, conforme a distancia ate P_interseccao / v_max."""
    return distancia(posicao_goleiro, interseccao) / V_MAX_GOLEIRO


def chave_estado(estado: State, ciclo: int) -> tuple[object, ...]:
    """Chave hashavel; o ciclo tambem determina a posicao/velocidade da bola."""
    pos_goleiro, vel_goleiro, estamina, _, _ = estado
    return (
        ciclo,
        round(pos_goleiro[0], 6),
        round(pos_goleiro[1], 6),
        round(vel_goleiro[0], 6),
        round(vel_goleiro[1], 6),
        round(estamina, 3),
    )


def criar_estado(
    pos_goleiro: Position,
    vel_goleiro: Velocity,
    estamina: float,
    pos_bola_inicial: Position,
    vel_bola_inicial: Velocity,
    ciclo: int,
) -> State:
    return (
        pos_goleiro,
        vel_goleiro,
        estamina,
        posicao_bola_no_ciclo(pos_bola_inicial, vel_bola_inicial, ciclo),
        velocidade_bola_no_ciclo(vel_bola_inicial, ciclo),
    )


def sucessores(
    no: No,
    pos_bola_inicial: Position,
    vel_bola_inicial: Velocity,
    interseccao: Position,
) -> list[No]:
    pos_goleiro, _, estamina, _, _ = no.estado
    proximo_ciclo = no.g + 1
    sucessores_no: list[No] = []

    if estamina >= CUSTO_DASH:
        for nome, dx, dy in RAIZES_DIRECOES:
            norma = math.hypot(dx, dy)
            deslocamento = (
                V_MAX_GOLEIRO * dx / norma,
                V_MAX_GOLEIRO * dy / norma,
            )
            nova_posicao = (
                round(pos_goleiro[0] + deslocamento[0], 10),
                round(pos_goleiro[1] + deslocamento[1], 10),
            )
            if not dentro_da_grande_area(nova_posicao):
                continue

            novo_estado = criar_estado(
                nova_posicao,
                deslocamento,
                estamina - CUSTO_DASH,
                pos_bola_inicial,
                vel_bola_inicial,
                proximo_ciclo,
            )
            sucessores_no.append(
                No(
                    estado=novo_estado,
                    pai=no,
                    acao=f"dash({nome})",
                    profundidade=no.profundidade + 1,
                    g=proximo_ciclo,
                    h=heuristica(nova_posicao, interseccao),
                )
            )

    # Esperar permite chegar antes e permanecer em posicao ate o ciclo da bola.
    estado_espera = criar_estado(
        pos_goleiro,
        (0.0, 0.0),
        estamina,
        pos_bola_inicial,
        vel_bola_inicial,
        proximo_ciclo,
    )
    sucessores_no.append(
        No(
            estado=estado_espera,
            pai=no,
            acao="esperar",
            profundidade=no.profundidade + 1,
            g=proximo_ciclo,
            h=heuristica(pos_goleiro, interseccao),
        )
    )
    return sucessores_no


def a_estrela(
    estado_inicial: State,
    pos_bola_inicial: Position,
    vel_bola_inicial: Velocity,
    interseccao: Position,
    ciclo_interseccao: int,
) -> tuple[No | None, int]:
    """Busca em grafo com fronteira de prioridade e conjunto de explorados."""
    raiz = No(
        estado=estado_inicial,
        pai=None,
        acao="inicio",
        profundidade=0,
        g=0,
        h=heuristica(estado_inicial[0], interseccao),
    )
    contador = itertools.count()
    fronteira: list[tuple[float, int, No]] = [(raiz.f, next(contador), raiz)]
    melhor_g: dict[tuple[object, ...], int] = {chave_estado(raiz.estado, 0): 0}
    explorados: dict[tuple[object, ...], int] = {}
    total_expandidos = 0

    while fronteira:
        _, _, atual = heapq.heappop(fronteira)
        chave_atual = chave_estado(atual.estado, atual.g)

        if atual.g != melhor_g.get(chave_atual):
            continue
        if chave_atual in explorados:
            continue
        explorados[chave_atual] = atual.g
        total_expandidos += 1

        pos_goleiro = atual.estado[0]
        if (
            atual.g == ciclo_interseccao
            and dentro_da_grande_area(pos_goleiro)
            and distancia(pos_goleiro, interseccao) <= ALCANCE_CATCH
        ):
            return atual, total_expandidos

        if atual.g >= ciclo_interseccao:
            continue

        for proximo in sucessores(
            atual, pos_bola_inicial, vel_bola_inicial, interseccao
        ):
            chave_proxima = chave_estado(proximo.estado, proximo.g)
            if chave_proxima in explorados:
                continue
            if proximo.g >= melhor_g.get(chave_proxima, math.inf):
                continue
            melhor_g[chave_proxima] = proximo.g
            heapq.heappush(
                fronteira, (proximo.f, next(contador), proximo)
            )

    return None, total_expandidos


def reconstruir_caminho(final: No) -> list[No]:
    caminho: list[No] = []
    atual: No | None = final
    while atual is not None:
        caminho.append(atual)
        atual = atual.pai
    caminho.reverse()
    return caminho


def imprimir_solucao(
    final: No,
    interseccao: Position,
    ciclo_interseccao: int,
    total_expandidos: int,
) -> None:
    caminho = reconstruir_caminho(final)
    print(f"P_interseccao = ({interseccao[0]:.3f}, {interseccao[1]:.3f})")
    print(f"Ciclo previsto de interceptacao = {ciclo_interseccao}")
    print(f"Nos expandidos pelo A* = {total_expandidos}")
    print("\nCaminho da raiz ao objetivo:")

    for no in caminho:
        pos_g, vel_g, estamina, pos_b, vel_b = no.estado
        print(
            f"\n  profundidade={no.profundidade}, acao={no.acao}\n"
            f"    P_g=({pos_g[0]:.3f}, {pos_g[1]:.3f}), "
            f"V_g=({vel_g[0]:.3f}, {vel_g[1]:.3f}), E={estamina:.0f}\n"
            f"    P_b=({pos_b[0]:.3f}, {pos_b[1]:.3f}), "
            f"V_b=({vel_b[0]:.3f}, {vel_b[1]:.3f})\n"
            f"    g(x)={no.g:.3f}, h(x)={no.h:.3f}, f(x)={no.f:.3f}"
        )

    distancia_catch = distancia(final.estado[0], interseccao)
    print(
        f"\nObjetivo alcancado: executar 'catch' no ciclo {final.g}; "
        f"distancia ate a bola projetada = {distancia_catch:.3f} m "
        f"(limite {ALCANCE_CATCH:.1f} m)."
    )


def para_tela(posicao: Position) -> tuple[int, int]:
    x, y = posicao
    px = FIELD_RECT.left + (x - X_MIN) / (X_MAX - X_MIN) * FIELD_RECT.width
    py = FIELD_RECT.bottom - (y - Y_MIN) / (Y_MAX - Y_MIN) * FIELD_RECT.height
    return round(px), round(py)


def desenhar_texto(
    surface: pygame.Surface,
    font: pygame.font.Font,
    texto: str,
    posicao: tuple[int, int],
    cor: tuple[int, int, int] = COLOR_TEXT,
) -> None:
    surface.blit(font.render(texto, True, cor), posicao)


def desenhar_visualizacao(
    screen: pygame.Surface,
    fonts: dict[str, pygame.font.Font],
    caminho: list[No],
    interseccao: Position,
    indice_atual: int,
) -> None:
    screen.fill(COLOR_BACKGROUND)
    desenhar_texto(screen, fonts["title"], "ROBOCUP 2D  /  PLANEJAMENTO DO GOLEIRO", (56, 34))
    desenhar_texto(
        screen,
        fonts["small"],
        "A* calcula a rota; cada tecla revela o proximo ciclo",
        (57, 68),
        COLOR_MUTED,
    )

    pygame.draw.rect(screen, COLOR_FIELD, FIELD_RECT, border_radius=3)
    pygame.draw.rect(screen, COLOR_FIELD_LINE, FIELD_RECT, width=2, border_radius=3)

    # Grade metrificada, com eixos proporcionais as coordenadas do campo.
    for x in range(-50, -36, 2):
        start = para_tela((float(x), Y_MIN))
        end = para_tela((float(x), Y_MAX))
        pygame.draw.line(screen, (65, 119, 83), start, end, 1)
        desenhar_texto(screen, fonts["tiny"], str(x), (start[0] - 10, FIELD_RECT.bottom + 8), COLOR_MUTED)
    for y in range(-8, 11, 2):
        start = para_tela((X_MIN, float(y)))
        end = para_tela((X_MAX, float(y)))
        pygame.draw.line(screen, (65, 119, 83), start, end, 1)
        desenhar_texto(screen, fonts["tiny"], str(y), (FIELD_RECT.left - 27, start[1] - 8), COLOR_MUTED)

    # Projecao completa da bola, incluindo atrito, do estado inicial ao alvo.
    bola_projetada = [
        para_tela(posicao_bola_no_ciclo(caminho[0].estado[3], caminho[0].estado[4], ciclo))
        for ciclo in range(len(caminho))
    ]
    if len(bola_projetada) > 1:
        pygame.draw.lines(screen, COLOR_BALL_PATH, False, bola_projetada, 2)
        for ponto in bola_projetada[1:]:
            pygame.draw.circle(screen, COLOR_BALL_PATH, ponto, 3)

    # Plano completo e trecho ja executado sao diferenciados pela cor.
    pontos_plano = [para_tela(no.estado[0]) for no in caminho]
    if len(pontos_plano) > 1:
        pygame.draw.lines(screen, COLOR_PLAN, False, pontos_plano, 3)
        executados = pontos_plano[: indice_atual + 1]
        if len(executados) > 1:
            pygame.draw.lines(screen, COLOR_EXECUTED, False, executados, 4)
    for numero, ponto in enumerate(pontos_plano[1:], start=1):
        pygame.draw.circle(screen, COLOR_PLAN, ponto, 4)
        desenhar_texto(screen, fonts["tiny"], str(numero), (ponto[0] + 7, ponto[1] - 15), COLOR_TEXT)

    alvo_px = para_tela(interseccao)
    raio_catch_px = round(ALCANCE_CATCH * FIELD_RECT.width / (X_MAX - X_MIN))
    pygame.draw.circle(screen, (246, 221, 113), alvo_px, raio_catch_px, 1)
    pygame.draw.circle(screen, COLOR_PLAN, alvo_px, 7, 2)

    no_atual = caminho[indice_atual]
    pos_goleiro, _, _, pos_bola, _ = no_atual.estado
    goleiro_px = para_tela(pos_goleiro)
    bola_px = para_tela(pos_bola)
    pygame.draw.circle(screen, (15, 41, 54), goleiro_px, 15)
    pygame.draw.circle(screen, COLOR_KEEPER, goleiro_px, 12)
    pygame.draw.circle(screen, COLOR_TEXT, goleiro_px, 12, 2)
    pygame.draw.circle(screen, (72, 42, 28), bola_px, 9)
    pygame.draw.circle(screen, COLOR_BALL, bola_px, 7)

    # Painel de leitura do estado atual e dos valores efetivamente calculados.
    pygame.draw.rect(screen, COLOR_PANEL, HUD_RECT, border_radius=5)
    pygame.draw.rect(screen, (72, 91, 83), HUD_RECT, width=1, border_radius=5)
    x_text = HUD_RECT.left + 22
    desenhar_texto(screen, fonts["heading"], "ESTADO DA BUSCA", (x_text, HUD_RECT.top + 22))
    desenhar_texto(screen, fonts["small"], f"Ciclo atual   {no_atual.g} / {caminho[-1].g}", (x_text, HUD_RECT.top + 68), COLOR_MUTED)
    desenhar_texto(screen, fonts["small"], "Acao executada", (x_text, HUD_RECT.top + 110), COLOR_MUTED)
    acao = "catch" if indice_atual == len(caminho) - 1 else no_atual.acao
    desenhar_texto(screen, fonts["body"], acao, (x_text, HUD_RECT.top + 135), COLOR_PLAN)

    desenhar_texto(screen, fonts["small"], f"g(x)  {no_atual.g:.3f} ciclos", (x_text, HUD_RECT.top + 198))
    desenhar_texto(screen, fonts["small"], f"h(x)  {no_atual.h:.3f} ciclos", (x_text, HUD_RECT.top + 230))
    desenhar_texto(screen, fonts["small"], f"f(x)  {no_atual.f:.3f} ciclos", (x_text, HUD_RECT.top + 262))

    estamina = no_atual.estado[2]
    desenhar_texto(screen, fonts["small"], f"Estamina  {estamina:.0f}", (x_text, HUD_RECT.top + 318))
    barra = pygame.Rect(x_text, HUD_RECT.top + 347, 294, 9)
    pygame.draw.rect(screen, (54, 69, 64), barra, border_radius=4)
    preenchimento = barra.copy()
    preenchimento.width = round(barra.width * estamina / ESTAMINA_INICIAL)
    if preenchimento.width:
        pygame.draw.rect(screen, COLOR_EXECUTED, preenchimento, border_radius=4)

    desenhar_texto(screen, fonts["small"], "P_interseccao", (x_text, HUD_RECT.top + 390), COLOR_MUTED)
    desenhar_texto(screen, fonts["small"], f"({interseccao[0]:.3f}, {interseccao[1]:.3f}) m", (x_text, HUD_RECT.top + 414))

    pygame.draw.line(screen, (72, 91, 83), (x_text, HUD_RECT.top + 462), (HUD_RECT.right - 22, HUD_RECT.top + 462), 1)
    status = "PLANO CONCLUIDO" if indice_atual == len(caminho) - 1 else "AGUARDANDO COMANDO"
    status_cor = COLOR_EXECUTED if indice_atual == len(caminho) - 1 else COLOR_PLAN
    desenhar_texto(screen, fonts["tiny"], status, (x_text, HUD_RECT.top + 478), status_cor)
    desenhar_texto(screen, fonts["tiny"], "ESPACO / SETA DIREITA  avancar", (x_text, HUD_RECT.top + 510), COLOR_MUTED)
    desenhar_texto(screen, fonts["tiny"], "ESC  sair", (x_text, HUD_RECT.top + 534), COLOR_MUTED)

    # Legenda junto ao campo.
    legenda_y = FIELD_RECT.bottom + 34
    desenhar_texto(screen, fonts["tiny"], "GOLEIRO", (FIELD_RECT.left + 4, legenda_y), COLOR_KEEPER)
    desenhar_texto(screen, fonts["tiny"], "BOLA", (FIELD_RECT.left + 104, legenda_y), COLOR_BALL)
    desenhar_texto(screen, fonts["tiny"], "ROTA A*", (FIELD_RECT.left + 174, legenda_y), COLOR_PLAN)
    desenhar_texto(screen, fonts["tiny"], "TRECHO EXECUTADO", (FIELD_RECT.left + 265, legenda_y), COLOR_EXECUTED)


def executar_visualizacao(
    caminho: list[No],
    interseccao: Position,
) -> None:
    pygame.init()
    pygame.display.set_caption("RoboCup 2D - Planejamento do Goleiro com A*")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    fonts = {
        "title": pygame.font.SysFont("dejavusans", 24, bold=True),
        "heading": pygame.font.SysFont("dejavusans", 17, bold=True),
        "body": pygame.font.SysFont("dejavusans", 18, bold=True),
        "small": pygame.font.SysFont("dejavusans", 15),
        "tiny": pygame.font.SysFont("dejavusans", 12),
    }
    clock = pygame.time.Clock()
    indice_atual = 0
    executando = True

    while executando:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                executando = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    executando = False
                elif event.key in (pygame.K_SPACE, pygame.K_RIGHT):
                    indice_atual = min(indice_atual + 1, len(caminho) - 1)

        desenhar_visualizacao(screen, fonts, caminho, interseccao, indice_atual)
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()


def main() -> None:
    pos_goleiro_inicial = (-50.0, 0.0)
    vel_goleiro_inicial = (0.0, 0.0)
    pos_bola_inicial = (-40.0, 4.0)
    vel_bola_inicial = (-1.5, -0.3)

    if not dentro_da_grande_area(pos_goleiro_inicial):
        raise ValueError("A posicao inicial do goleiro esta fora da grande area")

    ciclo_interseccao, interseccao = calcular_interseccao(
        pos_goleiro_inicial,
        pos_bola_inicial,
        vel_bola_inicial,
        V_MAX_GOLEIRO,
    )
    estado_inicial = criar_estado(
        pos_goleiro_inicial,
        vel_goleiro_inicial,
        ESTAMINA_INICIAL,
        pos_bola_inicial,
        vel_bola_inicial,
        0,
    )

    print("=== Prova de conceito: agente goleiro com A* ===")
    print(f"Grande area: x=[{X_MIN}, {X_MAX}], y=[{Y_MIN}, {Y_MAX}]")
    print(
        f"Estado inicial: P_g={pos_goleiro_inicial}, V_g={vel_goleiro_inicial}, "
        f"E={ESTAMINA_INICIAL:.0f}, P_b={pos_bola_inicial}, V_b={vel_bola_inicial}"
    )
    print(f"Atrito da bola (gamma) = {GAMMA}; v_max_goleiro = {V_MAX_GOLEIRO} m/ciclo\n")

    final, total_expandidos = a_estrela(
        estado_inicial,
        pos_bola_inicial,
        vel_bola_inicial,
        interseccao,
        ciclo_interseccao,
    )
    if final is None:
        print(
            "Nao foi encontrada uma interceptacao dentro da grande area "
            "e do alcance do catch no ciclo previsto."
        )
        print(f"Nos expandidos pelo A* = {total_expandidos}")
        return

    imprimir_solucao(final, interseccao, ciclo_interseccao, total_expandidos)
    executar_visualizacao(reconstruir_caminho(final), interseccao)


if __name__ == "__main__":
    main()