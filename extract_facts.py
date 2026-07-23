"""연구개발비 정형 추출 PoC — DART 공시에서 3개 필드를 표준 스키마로 뽑는다.

[목적]
기존 파이프라인(dart_ingest.py)은 공시를 "비정형 텍스트 청크"로만 저장하므로,
정량 수치의 추출·단위환산이 매 질의마다 LLM 생성 단계에서 즉석으로 일어난다(재현성 없음).
이 모듈은 그 일을 *수집 시점 1회*로 옮겨, 기업 간 비교 가능한 정형 레코드를 만든다.

[핵심 설계 1] 단위 환산을 LLM에 맡기지 않는다.
LLM은 "표에 적힌 숫자 그대로 + 단위 표기"만 보고하고, 원 단위 환산은 파이썬이 곱한다.
LLM은 큰 수의 자릿수 처리에서 실수할 수 있으나 파이썬 곱셈은 결정적이기 때문이다.

[핵심 설계 2] 섹션 전체가 아니라 "관련도 높은 표"만 LLM에 넘긴다.
1차 시도에서 키워드 포함 여부만으로 표를 골랐더니 셀트리온에서 31개가 잡혀
컨텍스트가 오히려 커졌고(68,494자) TPM 한도(30,000)를 넘겨 실패했다.
이제 표마다 관련도 점수를 매겨 상위 N개만, 총량 상한 안에서 선택한다.

[핵심 설계 3] 등식 검증.
"총액 = 비용처리 + 자산화"가 맞는지 확인한다. 부등식(자산화 ≤ 총액)만으로는
엉뚱한 표의 합계를 집은 오류를 못 잡지만, 등식은 잡아낸다.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

# 수집(fetch) 로직은 dart_ingest에 이미 검증된 것이 있으므로 재사용한다.
# (밑줄 접두 함수지만 동일 프로젝트 내부 모듈이라 중복 구현보다 재사용이 안전하다)
from dart_ingest import (
    DART_VIEWER_BASE,
    TargetCompany,
    _collect_sections_for_report,
    _find_company_reference,
    _get_recent_reports,
)
from rag_engine import save_to_chroma

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

# PoC 대상 5개사 — 회귀 검증용 2개 + 표 양식이 다를 만한 3개.
POC_TARGETS: list[TargetCompany] = [
    TargetCompany("셀트리온", "068270"),
    TargetCompany("한미약품", "128940"),
    TargetCompany("삼성바이오로직스", "207940"),
    TargetCompany("유한양행", "000100"),
    TargetCompany("종근당", "185750"),
]

# 수집 대상 섹션 (연구개발비 주석·개발비 명세가 여기 있다)
FACT_SECTION_KEYWORDS: tuple[str, ...] = ("무형자산", "연구개발")

# 표 관련도 점수 — 구체적인 표현일수록 높은 가중치.
# "개발비"처럼 흔한 말만으로 표를 채택하면 무관한 표가 대량 유입된다(1차 시도의 실패 원인).
TABLE_SCORE_KEYWORDS: dict[str, int] = {
    "연구개발비용": 5,
    "경상연구개발": 3,
    "연구개발비": 3,
    "개발비": 2,
    "연구개발": 1,
    "무형자산": 1,
}

# 상한은 TPM(30,000)에서 역산한다. 실측 1자≈0.45토큰이므로 45,000자 ≈ 20,000토큰.
# [주의] 25,000자로 조였더니 핵심 표가 잘려 추출이 통째로 실패했다(2026-07-23).
# 성공 사례(유한양행 43,366자)가 TPM을 넘지 않았으므로 그 수준까지 허용한다.
MAX_TABLES = 20
MAX_TABLE_CHARS = 45_000

# 표 바로 앞 몇 줄을 함께 담을지. 표 제목과 "(단위: 천원)" 표기가 표 밖에 있기 때문에
# 이 줄들을 놓치면 단위를 알 수 없게 된다.
TABLE_CONTEXT_LINES = 6

# 폴백(표 추출 실패) 시에만 적용되는 상한
MAX_CONTEXT_CHARS = int(os.getenv("POC_MAX_CONTEXT", "25000"))

# 등식 검증 허용오차 — 총액 대비 이 비율을 넘게 어긋나면 추출 오류로 본다.
EQUATION_TOLERANCE = 0.02

# TPM(분당 토큰) 한도에 걸렸을 때 대기 시간. 한도는 분당 리셋되므로 60초+ 대기하면 복구된다.
RATE_LIMIT_WAIT_SECONDS = 65
MAX_LLM_RETRIES = 3

# 단위 표기 → 원 단위 배수. LLM이 보고한 표의 단위를 파이썬이 환산한다.
UNIT_MULTIPLIER: dict[str, int] = {
    "원": 1,
    "천원": 1_000,
    "백만원": 1_000_000,
    "십억원": 1_000_000_000,
    "억원": 100_000_000,
    "조원": 1_000_000_000_000,
}


class RDFactsRaw(BaseModel):
    """LLM이 채우는 '빈 표'. 환산하지 않은 원본 숫자를 그대로 받는다."""

    rd_total_raw: float | None = Field(
        default=None,
        description="연구개발비 주석의 당기 연구개발비 총액(합계/총계 행). 정부보조금 차감 전. 표에 적힌 숫자 그대로.",
    )
    rd_capitalized_raw: float | None = Field(
        default=None,
        description="당기 발생 개발비(무형자산으로 자산화된 금액). 표에 적힌 숫자 그대로.",
    )
    rd_expensed_raw: float | None = Field(
        default=None,
        description="당기 비용 처리된 연구개발비(판매비와관리비·제조경비 등에 계상된 금액의 합). 표에 적힌 숫자 그대로.",
    )
    unit: str = Field(
        default="",
        description="표의 단위 표기. '원','천원','백만원','억원' 중 하나. 확인 불가 시 빈 문자열.",
    )
    fiscal_year: str = Field(default="", description="이 수치가 속한 회계연도(예: 2025).")
    evidence: str = Field(default="", description="근거가 된 표 이름과 행 이름을 한 줄로.")


@dataclass
class RDFacts:
    """검증까지 마친 정형 레코드 (원 단위)."""

    company: str
    year: str
    rd_total: int | None
    rd_capitalized: int | None
    rd_expensed: int | None
    unit_original: str
    fiscal_year: str
    evidence: str
    context_mode: str  # "표추출" | "폴백(섹션전체)"
    context_chars: int
    rcp_no: str = ""
    source_url: str = ""
    raw_values: tuple[float | None, float | None, float | None] = (None, None, None)
    issues: list[str] = field(default_factory=list)

    @property
    def ratio(self) -> float | None:
        if not self.rd_total or self.rd_capitalized is None:
            return None
        return self.rd_capitalized / self.rd_total

    @property
    def passed(self) -> bool:
        return not self.issues


SYSTEM_PROMPT = """당신은 K-IFRS에 정통한 회계 전문가입니다.
DART 사업보고서 발췌에서 연구개발비 관련 수치를 정확히 찾아 보고하는 것이 임무입니다.

[반드시 지킬 것]
1. 표에 적힌 숫자를 **그대로** 보고하세요. 단위 환산을 하지 마세요(환산은 시스템이 합니다).
   - 표에 "1,402,678"이라 적혀 있으면 1402678 로 보고. 1,402,678,000 으로 바꾸지 마세요.
2. unit에는 표의 단위 표기를 그대로 적으세요. "(단위: 천원)" → "천원".
3. 근거를 찾지 못하면 추측하지 말고 null로 두세요. 지어내면 안 됩니다.
"""

USER_PROMPT_TEMPLATE = """[기업] {company}
[보고서] {report_nm}

다음 세 수치를 찾아주세요. 셋은 "총액 = 비용처리 + 자산화" 관계입니다.

1. rd_total_raw — 당기 **연구개발비 총액**
   - 연구개발비용 주석의 "합계" 또는 "총계" 행
   - **정부보조금 차감 전** 금액 (차감 전후가 모두 있으면 차감 전을 택할 것)

2. rd_capitalized_raw — 당기 **발생 개발비**(자산화액)
   - 무형자산으로 인식한 개발비 중 **당기 발생액**
   - 기말 장부금액이 아니라 당기에 새로 자산화된 금액
   - 자산화가 없으면 0

3. rd_expensed_raw — 당기 **비용 처리**된 연구개발비
   - 판매비와관리비 + 제조경비 등에 비용으로 계상된 금액의 **합계**
   - 회계처리 구분이 여러 행으로 나뉘어 있으면 비용 항목을 모두 더할 것

여러 회계연도가 병기되어 있으면 **가장 최근(당기)** 수치를 택하고, fiscal_year에 그 연도를 적으세요.

[공시 발췌]
{context}
"""


def _score_table_block(block: str) -> int:
    """표 블록의 관련도 점수. 구체적 표현일수록 높다."""
    score = sum(weight for keyword, weight in TABLE_SCORE_KEYWORDS.items() if keyword in block)
    if "합계" in block or "| 계 " in block:
        score += 1  # 총액 행이 있는 표일 가능성
    return score


def _extract_relevant_tables(text: str) -> list[str]:
    """마크다운 표 블록 중 연구개발비 관련도가 높은 것만 골라낸다.

    _html_to_markdown이 생성한 표는 '|'로 시작하는 연속 줄이다. 표 경계를 인식해
    블록으로 자르고, 표 바로 앞 몇 줄(제목·단위 표기)을 함께 담는다.
    겹치는 범위는 병합해 중복을 없애고, 점수 상위 N개를 총량 상한 안에서 선택한다.
    """
    lines = text.split("\n")

    # 1) 표 블록의 줄 범위 수집. 표 앞 컨텍스트가 직전 표와 겹치면 그 부분만 잘라낸다.
    # [주의] 겹치는 범위를 '병합'하면 연속된 표들이 하나의 거대 블록이 되고,
    # 그 블록이 상한을 넘으면 핵심 표까지 통째로 버려진다(2026-07-23 회귀 원인).
    # 따라서 병합하지 않고 표 단위를 유지한 채 중복 줄만 제거한다.
    spans: list[tuple[int, int]] = []
    index = 0
    previous_end = 0
    while index < len(lines):
        if lines[index].lstrip().startswith("|"):
            table_start = index
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                index += 1
            context_start = max(previous_end, table_start - TABLE_CONTEXT_LINES)
            spans.append((context_start, index))
            previous_end = index
        else:
            index += 1

    # 2) 점수 매겨 상위부터 선택 (관련도 높은 표를 앞에 두면 lost-in-the-middle 회피에도 유리)
    scored = [
        (_score_table_block("\n".join(lines[start:end])), "\n".join(lines[start:end]))
        for start, end in spans
    ]
    scored = [(score, block) for score, block in scored if score > 0]
    scored.sort(key=lambda item: item[0], reverse=True)

    picked: list[str] = []
    total = 0
    for _score, block in scored[:MAX_TABLES]:
        if total + len(block) > MAX_TABLE_CHARS:
            continue  # 큰 블록은 건너뛰되, 뒤의 작은 블록은 담을 수 있게 한다
        picked.append(block)
        total += len(block)
    return picked


def _build_context(sections: list[tuple[object, str]]) -> tuple[str, str]:
    """LLM에 넘길 컨텍스트를 만든다. 반환: (컨텍스트, 방식라벨)"""
    section_texts: list[str] = []
    for node, text in sections:
        title = getattr(node, "title", "") or ""
        if any(keyword in title for keyword in FACT_SECTION_KEYWORDS):
            section_texts.append(f"===== [{title}] =====\n{text}")

    if not section_texts:
        print("  [warn] 연구개발/무형자산 섹션 미발견 — 전체 섹션 사용")
        section_texts = [f"===== [{getattr(n, 'title', '')}] =====\n{t}" for n, t in sections]

    full_text = "\n\n".join(section_texts)

    tables = _extract_relevant_tables(full_text)
    if tables:
        context = "\n\n---\n\n".join(tables)
        saved = 100 - (len(context) * 100 // max(len(full_text), 1))
        print(f"  [ok] 관련 표 {len(tables)}개 선택: {len(context):,}자 (섹션전체 {len(full_text):,}자 대비 {saved}% 절감)")
        return context, "표추출"

    print(f"  [warn] 관련 표 미발견 — 섹션 전체로 폴백 ({len(full_text):,}자)")
    if len(full_text) > MAX_CONTEXT_CHARS:
        print(f"  [warn] {MAX_CONTEXT_CHARS:,}자로 절단 ({len(full_text) - MAX_CONTEXT_CHARS:,}자 버림)")
        full_text = full_text[:MAX_CONTEXT_CHARS] + "\n...(이하 생략)"
    return full_text, "폴백(섹션전체)"


def _normalize_unit(raw: float | None, unit: str) -> int | None:
    """표의 원본 숫자 × 단위 배수 → 원 단위 정수. LLM이 아닌 파이썬이 계산한다."""
    if raw is None:
        return None
    multiplier = UNIT_MULTIPLIER.get(unit.strip())
    if multiplier is None:
        return None  # 알 수 없는 단위는 환산하지 않는다(조용한 오류보다 명시적 실패)
    return int(round(raw * multiplier))


def _validate_facts(facts: RDFacts) -> list[str]:
    """규칙 기반 검증. LLM 추출이 틀렸을 때 잡아내는 안전망."""
    issues: list[str] = []

    if facts.rd_total is None:
        issues.append("rd_total 추출 실패")
    if facts.rd_capitalized is None:
        issues.append("rd_capitalized 추출 실패")
    if facts.rd_expensed is None:
        issues.append("rd_expensed 추출 실패")
    if not facts.unit_original:
        issues.append("단위 표기 미확인")
    elif facts.unit_original not in UNIT_MULTIPLIER:
        issues.append(f"알 수 없는 단위: {facts.unit_original}")

    if facts.rd_total is not None and facts.rd_total <= 0:
        issues.append("rd_total이 0 이하")
    if facts.rd_capitalized is not None and facts.rd_capitalized < 0:
        issues.append("rd_capitalized가 음수")

    # 부등식: 자산화액이 총액을 넘을 수 없다
    if facts.rd_total is not None and facts.rd_capitalized is not None:
        if facts.rd_capitalized > facts.rd_total:
            issues.append("자산화액 > 총액 (정합성 위반)")

    # 등식: 총액 = 비용처리 + 자산화
    if None not in (facts.rd_total, facts.rd_capitalized, facts.rd_expensed):
        expected = facts.rd_expensed + facts.rd_capitalized  # type: ignore[operator]
        diff = abs(facts.rd_total - expected)  # type: ignore[operator]
        if diff > facts.rd_total * EQUATION_TOLERANCE:  # type: ignore[operator]
            pct = diff * 100 / facts.rd_total  # type: ignore[operator]
            issues.append(f"등식 불일치: 총액≠비용화+자산화 (차이 {diff:,}원, {pct:.1f}%)")

    return issues


def _invoke_with_retry(llm, messages: list) -> RDFactsRaw:
    """TPM 한도(429)에 걸리면 대기 후 재시도. 분당 한도이므로 60초+ 기다리면 복구된다."""
    last_error: Exception | None = None
    for attempt in range(MAX_LLM_RETRIES):
        try:
            return llm.invoke(messages)
        except Exception as e:
            last_error = e
            message = str(e).lower()
            is_rate_limit = "rate_limit" in message or "429" in message or "tokens per min" in message
            if not is_rate_limit or attempt == MAX_LLM_RETRIES - 1:
                raise
            print(f"  [warn] TPM 한도 도달 — {RATE_LIMIT_WAIT_SECONDS}초 대기 후 재시도 ({attempt + 1}/{MAX_LLM_RETRIES - 1})")
            time.sleep(RATE_LIMIT_WAIT_SECONDS)
    raise last_error if last_error else RuntimeError("LLM 호출 실패")


def extract_rd_facts(company: str, report: dict[str, str], sections: list[tuple[object, str]]) -> RDFacts:
    """공시 섹션에서 연구개발비 3개 필드를 추출해 검증까지 마친 레코드를 반환한다."""
    context, mode = _build_context(sections)

    llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(RDFactsRaw)
    prompt = USER_PROMPT_TEMPLATE.format(
        company=company,
        report_nm=report.get("report_nm", ""),
        context=context,
    )
    raw = _invoke_with_retry(llm, [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])

    facts = RDFacts(
        company=company,
        year=report.get("report_year", ""),
        rd_total=_normalize_unit(raw.rd_total_raw, raw.unit),
        rd_capitalized=_normalize_unit(raw.rd_capitalized_raw, raw.unit),
        rd_expensed=_normalize_unit(raw.rd_expensed_raw, raw.unit),
        unit_original=raw.unit,
        fiscal_year=raw.fiscal_year,
        evidence=raw.evidence,
        context_mode=mode,
        context_chars=len(context),
        rcp_no=report.get("rcp_no", ""),
        source_url=f"{DART_VIEWER_BASE}/dsaf001/main.do?rcpNo={report.get('rcp_no', '')}",
        raw_values=(raw.rd_total_raw, raw.rd_capitalized_raw, raw.rd_expensed_raw),
    )
    facts.issues = _validate_facts(facts)
    return facts


def _fmt_won(value: int | None) -> str:
    return f"{value:,}원" if value is not None else "—"


def _fmt_raw(value: float | None) -> str:
    return f"{value:,.0f}" if value is not None else "—"


def print_result(facts: RDFacts) -> None:
    raw_total, raw_cap, raw_exp = facts.raw_values
    ratio_text = f"{facts.ratio * 100:.1f}%" if facts.ratio is not None else "—"

    print("\n" + "=" * 72)
    print(f"[{facts.company}]  보고서연도 {facts.year} · LLM인식 회계연도 {facts.fiscal_year or '—'}")
    print(f"  입력방식    {facts.context_mode} ({facts.context_chars:,}자)")
    print("-" * 72)
    print(f"  원본 추출   총액 {_fmt_raw(raw_total)} = 비용화 {_fmt_raw(raw_exp)} + 자산화 {_fmt_raw(raw_cap)}  (단위: {facts.unit_original or '미확인'})")
    print(f"  원 환산     총액   {_fmt_won(facts.rd_total)}")
    print(f"              비용화 {_fmt_won(facts.rd_expensed)}")
    print(f"              자산화 {_fmt_won(facts.rd_capitalized)}")
    print(f"  자산화율    {ratio_text}")
    print(f"  근거        {facts.evidence or '—'}")
    if facts.passed:
        print("  검증        [PASS] 부등식·등식 모두 통과")
    else:
        print(f"  검증        [FAIL] {' / '.join(facts.issues)}")
    print("=" * 72)


CSV_PATH = BASE_DIR / "dart_facts.csv"
FACTS_COLLECTION = "dart_facts"
CSV_FIELDS = [
    "company", "year", "fiscal_year",
    "rd_total", "rd_capitalized", "rd_expensed", "capitalization_ratio",
    "unit_original", "evidence", "source_url", "validation", "issues", "extracted_at",
]


def _facts_to_row(facts: RDFacts) -> dict[str, str]:
    return {
        "company": facts.company,
        "year": facts.year,
        "fiscal_year": facts.fiscal_year,
        "rd_total": str(facts.rd_total) if facts.rd_total is not None else "",
        "rd_capitalized": str(facts.rd_capitalized) if facts.rd_capitalized is not None else "",
        "rd_expensed": str(facts.rd_expensed) if facts.rd_expensed is not None else "",
        "capitalization_ratio": f"{facts.ratio:.4f}" if facts.ratio is not None else "",
        "unit_original": facts.unit_original,
        "evidence": facts.evidence,
        "source_url": facts.source_url,
        "validation": "PASS" if facts.passed else "FAIL",
        "issues": " / ".join(facts.issues),
        "extracted_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def save_to_csv(results: list[RDFacts]) -> None:
    """정형 레코드를 CSV로 저장한다. 이 파일이 단일 진실원천(SSOT)이다.

    company_year를 키로 upsert하므로 몇 번을 실행해도 같은 기업·연도는 한 행만 남고
    최신 값으로 갱신된다(멱등). 부분 실행 후 이어 돌려도 기존 행이 보존된다.
    Excel에서 한글이 깨지지 않도록 utf-8-sig(BOM)로 쓴다.
    """
    rows: dict[str, dict[str, str]] = {}

    if CSV_PATH.exists():
        with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rows[f"{row.get('company', '')}_{row.get('year', '')}"] = row

    before = len(rows)
    for facts in results:
        rows[f"{facts.company}_{facts.year}"] = _facts_to_row(facts)

    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())

    added = len(rows) - before
    print(f"[ok] CSV 저장: {CSV_PATH.name} (총 {len(rows)}행, 신규 {added}건, 갱신 {len(results) - added}건)")


def save_to_collection(results: list[RDFacts]) -> None:
    """검색용 ChromaDB 컬렉션에 저장한다. CSV에서 파생된 사본이다.

    검증 실패 건은 저장하지 않는다 — 틀린 값이 검색에 노출되면 안 되기 때문이다.
    """
    docs: list[Document] = []
    for facts in results:
        if not facts.passed:
            print(f"  [skip] {facts.company}: 검증 실패 건은 컬렉션에 넣지 않음")
            continue

        content = (
            f"{facts.company} {facts.fiscal_year or facts.year}년 연구개발비 "
            f"총액 {facts.rd_total:,}원, 비용처리 {facts.rd_expensed:,}원, "
            f"자산화 {facts.rd_capitalized:,}원, 자산화율 {facts.ratio * 100:.1f}%"  # type: ignore[operator]
        )
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "company": facts.company,
                    "year": facts.year,
                    "fiscal_year": facts.fiscal_year,
                    "rd_total": facts.rd_total,
                    "rd_capitalized": facts.rd_capitalized,
                    "rd_expensed": facts.rd_expensed,
                    "capitalization_ratio": round(facts.ratio, 4),  # type: ignore[arg-type]
                    "unit_original": facts.unit_original,
                    "source": "dart_facts",
                    "section_type": "rd_fact",
                    "source_url": facts.source_url,
                },
            )
        )

    if not docs:
        print("[skip] 컬렉션 저장할 유효 레코드 없음")
        return

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    save_to_chroma(
        FACTS_COLLECTION,
        embeddings,
        docs,
        id_builder=lambda d, _i: f"{d.metadata['company']}_{d.metadata['year']}",
    )
    print(f"[ok] 컬렉션 저장: {FACTS_COLLECTION} ({len(docs)}건)")


def run_for_company(api_key: str, target: TargetCompany) -> RDFacts | None:
    print(f"\n[진행] {target.company_name} 처리 시작")

    ref = _find_company_reference(api_key, target.company_name, target.stock_code, target.aliases)
    if not ref:
        print(f"[skip] {target.company_name}: corp_code 조회 실패")
        return None

    corp_code, _stock_code, _resolved = ref
    reports = _get_recent_reports(api_key, corp_code)
    if not reports:
        print(f"[skip] {target.company_name}: 사업보고서 없음")
        return None

    report = reports[0]  # 최신 1건만 (PoC 범위)
    print(f"  [info] 보고서: {report.get('report_nm', '')}")

    sections, _parent = _collect_sections_for_report(report["rcp_no"])
    if not sections:
        print(f"[skip] {target.company_name}: 섹션 수집 실패")
        return None
    print(f"  [info] 섹션 {len(sections)}개 수집 완료")

    try:
        return extract_rd_facts(target.company_name, report, sections)
    except Exception as e:
        print(f"[fail] {target.company_name}: 추출 실패 — {e}")
        return None


def main() -> None:
    print("[시작] 연구개발비 정형 추출 PoC (3필드 · 5개사 · 관련도 상위 표만)")

    dart_key = os.getenv("DART_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if not dart_key or dart_key == "your_dart_api_key_here":
        print("[error] DART_API_KEY 없음")
        sys.exit(1)
    if not openai_key or openai_key == "your_openai_api_key_here":
        print("[error] OPENAI_API_KEY 없음")
        sys.exit(1)

    results: list[RDFacts] = []
    for target in POC_TARGETS:
        facts = run_for_company(dart_key, target)
        if facts:
            results.append(facts)
            print_result(facts)

    # 표준 스키마 비교표 — "양식이 달라도 같은 축에서 비교되는가"가 이 PoC의 핵심 질문
    print("\n\n[요약] 표준 스키마 비교표")
    print("-" * 92)
    print(f"{'기업':<18}{'연구개발비 총액':>20}{'비용화':>19}{'자산화':>19}{'자산화율':>9}{'검증':>6}")
    print("-" * 92)
    for facts in results:
        ratio_text = f"{facts.ratio * 100:.1f}%" if facts.ratio is not None else "—"
        mark = "PASS" if facts.passed else "FAIL"
        print(
            f"{facts.company:<18}{_fmt_won(facts.rd_total):>20}{_fmt_won(facts.rd_expensed):>19}"
            f"{_fmt_won(facts.rd_capitalized):>19}{ratio_text:>9}{mark:>6}"
        )
    print("-" * 92)

    passed = sum(1 for f in results if f.passed)
    table_mode = sum(1 for f in results if f.context_mode == "표추출")
    avg_chars = sum(f.context_chars for f in results) // max(len(results), 1)
    print(f"\n[완료] {len(results)}/{len(POC_TARGETS)}건 추출 · 검증통과 {passed}건")
    print(f"       표추출 경로 {table_mode}건 / 폴백 {len(results) - table_mode}건 · 평균 컨텍스트 {avg_chars:,}자")

    # 저장: CSV가 원본(SSOT), 컬렉션은 검색용 파생본
    if results:
        print("\n[저장] 정형 레코드 기록")
        save_to_csv(results)
        save_to_collection(results)

    print("\n※ 수치를 DART 원문과 대조해 주세요. 특히 FAIL 항목은 원인 확인이 필요합니다.")


if __name__ == "__main__":
    main()
