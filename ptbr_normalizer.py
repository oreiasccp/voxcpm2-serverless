"""Normalizador determinístico de texto PT-BR e divisor de frases para o VoxCPM2."""

import re

_UNIDADES = ("", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove")
_DEZ_A_DEZENOVE = (
    "dez", "onze", "doze", "treze", "catorze", "quinze",
    "dezesseis", "dezessete", "dezoito", "dezenove",
)
_DEZENAS = ("", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa")
_CENTENAS = (
    "", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos",
    "seiscentos", "setecentos", "oitocentos", "novecentos",
)


def _centena_pt(n: int) -> str:
    if n == 0:
        return ""
    if n == 100:
        return "cem"
    c, resto = divmod(n, 100)
    partes = []
    if c:
        partes.append(_CENTENAS[c])
    if 10 <= resto <= 19:
        partes.append(_DEZ_A_DEZENOVE[resto - 10])
    else:
        d, u = divmod(resto, 10)
        if d:
            partes.append(_DEZENAS[d])
        if u:
            partes.append(_UNIDADES[u])
    return " e ".join(partes)


def inteiro_por_extenso(n: int) -> str:
    """Converte inteiro não-negativo (até 999.999.999) para português do Brasil."""
    if n < 0:
        return "menos " + inteiro_por_extenso(-n)
    if n == 0:
        return "zero"
    if n >= 1_000_000_000:
        return str(n)

    milhoes, resto = divmod(n, 1_000_000)
    milhares, unidades = divmod(resto, 1_000)
    partes: list[str] = []

    if milhoes:
        partes.append("um milhão" if milhoes == 1 else f"{_centena_pt(milhoes)} milhões")
    if milhares:
        partes.append("mil" if milhares == 1 else f"{_centena_pt(milhares)} mil")
    if unidades:
        u_txt = _centena_pt(unidades)
        if partes:
            sep = " e " if (unidades < 100 or unidades % 100 == 0) else " "
            return " ".join(partes) + sep + u_txt
        return u_txt
    if len(partes) == 2:
        sep = " e " if (milhares < 100 or milhares % 100 == 0) else " "
        return partes[0] + sep + partes[1]
    return partes[0]


def _parse_int_pt(raw: str) -> int:
    return int(raw.replace(".", ""))


def _moeda_repl(m: re.Match) -> str:
    reais = _parse_int_pt(m.group(1))
    centavos_raw = m.group(2)
    out = []
    if reais:
        suf = "real" if reais == 1 else "reais"
        out.append(f"{inteiro_por_extenso(reais)} {suf}")
    if centavos_raw:
        centavos = int(centavos_raw.ljust(2, "0")[:2])
        if centavos:
            suf = "centavo" if centavos == 1 else "centavos"
            out.append(f"{inteiro_por_extenso(centavos)} {suf}")
    return " e ".join(out) if out else "zero reais"


def _unidade_repl(m: re.Match) -> str:
    n = _parse_int_pt(m.group(1))
    unit = m.group(2).lower()
    mapa = {
        "km": ("quilômetro", "quilômetros"),
        "kg": ("quilo", "quilos"),
        "gb": ("giga", "gigas"),
        "mb": ("mega", "megas"),
        "ms": ("milissegundo", "milissegundos"),
        "min": ("minuto", "minutos"),
        "h": ("hora", "horas"),
        "m": ("metro", "metros"),
        "cm": ("centímetro", "centímetros"),
    }
    sing, plur = mapa[unit]
    return f"{inteiro_por_extenso(n)} {sing if n == 1 else plur}"


def _hora_repl(m: re.Match) -> str:
    h, mn = int(m.group(1)), int(m.group(2))
    h_txt = "uma hora" if h == 1 else f"{inteiro_por_extenso(h)} horas"
    if mn == 0:
        return h_txt
    if mn == 30:
        return f"{h_txt} e meia"
    return f"{h_txt} e {inteiro_por_extenso(mn)}"


def _pct_repl(m: re.Match) -> str:
    inteiro = _parse_int_pt(m.group(1))
    dec = m.group(2)
    if dec:
        return f"{inteiro_por_extenso(inteiro)} vírgula {inteiro_por_extenso(int(dec))} por cento"
    return f"{inteiro_por_extenso(inteiro)} por cento"


def _vezes_repl(m: re.Match) -> str:
    n = _parse_int_pt(m.group(1))
    return f"{inteiro_por_extenso(n)} vez" if n == 1 else f"{inteiro_por_extenso(n)} vezes"


def _decimal_repl(m: re.Match) -> str:
    inteiro = _parse_int_pt(m.group(1))
    dec = m.group(2)
    return f"{inteiro_por_extenso(inteiro)} vírgula {inteiro_por_extenso(int(dec))}"


def _numero_isolado_repl(m: re.Match) -> str:
    return inteiro_por_extenso(_parse_int_pt(m.group(0)))


def normalizar_ptbr(texto: str) -> str:
    """Converte moedas, unidades, horas, percentuais, domínios e números para PT-BR falado."""
    s = texto.strip()
    s = re.sub(r"\.com\.br\b", " ponto com ponto bê érre", s, flags=re.IGNORECASE)
    s = re.sub(r"\.com\b", " ponto com", s, flags=re.IGNORECASE)
    s = re.sub(r"\bR\$\s*(\d{1,3}(?:\.\d{3})*|\d+)(?:,(\d{1,2}))?\b", _moeda_repl, s)
    s = re.sub(r"\b(\d{1,2})h(\d{2})\b", _hora_repl, s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3})*|\d+)(?:,(\d{1,2}))?\s*%", _pct_repl, s)
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3})*|\d+)\s*x\b", _vezes_repl, s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3})*|\d+)\s*(km|kg|gb|mb|ms|min|cm|h|m)\b", _unidade_repl, s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3})*|\d+),(\d{1,2})\b", _decimal_repl, s)
    s = re.sub(r"\b\d{1,3}(?:\.\d{3})+\b|\b\d{1,9}\b", _numero_isolado_repl, s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def dividir_frases(texto: str, max_chars: int = 220) -> list[str]:
    """Quebra texto longo em frases curtas para manter o VoxCPM2 estável."""
    limpo = re.sub(r"\s+", " ", texto).strip()
    if not limpo:
        return []
    # Protege reticências e pontos numéricos antes de dividir por pontuação final.
    bruto = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ0-9(])", limpo)
    frases: list[str] = []
    for bloco in bruto:
        b = bloco.strip()
        if not b:
            continue
        if len(b) <= max_chars:
            frases.append(b)
            continue
        # Subdivide frases muito longas em vírgulas/ponto-e-vírgula sem cortar palavras.
        atual = ""
        for pedaco in re.split(r"(?<=[,;:])\s+", b):
            if atual and len(atual) + 1 + len(pedaco) > max_chars:
                frases.append(atual)
                atual = pedaco
            else:
                atual = f"{atual} {pedaco}".strip()
        if atual:
            frases.append(atual)
    return frases


def calcular_wer(referencia: str, hipotese: str) -> float:
    """Calcula WER palavra a palavra ignorando pontuação e caixa."""
    norm = lambda t: re.sub(r"[^\w\s]", " ", t.lower()).split()
    r, h = norm(referencia), norm(hipotese)
    if not r:
        return 0.0
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[-1] / len(r)
