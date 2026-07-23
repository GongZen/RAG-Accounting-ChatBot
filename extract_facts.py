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
    TARGET_COMPANIES,
    TargetCompany,
    _collect_sections_for_report,
    _find_company_reference,
    _get_recent_reports,
)
from rag_engine import save_to_chroma

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")

# 추출 대상은 dart_ingest의 32개사 전체를 기본으로 한다.
# 빠른 검증용으로 EXTRACT_LIMIT(앞 N개) 또는 EXTRACT_ONLY(쉼표구분 기업명)로 좁힐 수 있다.
def _resolve_targets() -> list[TargetCompany]:
    only = os.getenv("EXTRACT_ONLY", "").strip()
    if only:
        names = {name.strip() for name in only.split(",")}
        return [t for t in TARGET_COMPANIES if t.company_name in names]
    targets = list(TARGET_COMPANIES)
    limit = os.getenv("EXTRACT_LIMIT", "").strip()
    if limit:
        targets = targets[: int(limit)]
    return targets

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

# 원문 자체의 집계가 어긋나 CPA가 "소스 오류"로 확인한 건. 우리 추출값은 원문에 충실하므로
# 등식 불일치를 '추출 오류'가 아니라 '원문이상'으로 별도 분류한다.
# 차바이오텍 2025: 회계처리금액계(21,309,426)+보조금(0) ≠ 연구개발비용합계(22,023,856), 원문에서도 사유 불명.
KNOWN_SOURCE_ANOMALIES: dict[str, str] = {
    "차바이오텍_2025": "원문 집계 불일치(CPA 확인): 회계처리금액계+보조금 ≠ 연구개발비용합계. 추출값은 원문에 충실.",
}

# 표 구조가 표준을 크게 벗어나(값별 단위 상이·사업부 분할 등) LLM이 값별 단위를 일관되게
# 못 읽는 기업. CPA가 원문에서 확정한 값을 직접 사용한다(fetch·LLM 스킵 → 크레딧 절감).
# human-in-the-loop의 극단 — 자동추출이 반복 실패한 특수 케이스를 인간 검증자가 확정.
# 값은 모두 원 단위. (유한양행: 백만원 표를 환산 / HK이노엔: 원 단위 표)
MANUAL_FACTS: dict[str, dict] = {
    "유한양행": {
        "year": "2025", "fiscal_year": "2025",
        "rd_total": 242_399_000_000,       # 연구개발비용 합계 (백만원)
        "rd_capitalized": -6_410_000_000,  # 개발비 순변동: 발생7,980 - 상각12,852 - 손상1,538
        "rd_expensed": 248_809_000_000,    # 제조연구비29,095 + 경상개발비219,714
        "rd_subsidy": 0,
        "evidence": "CPA 원문 확정값 — 개발비 상각·손상 별도행 존재, 값별 단위 상이로 자동추출 불가",
        "source_url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260312001236",
    },
    "HK이노엔": {
        "year": "2025", "fiscal_year": "2025",
        "rd_total": 85_856_385_645,        # 보조금 차감전 연구개발비 소계 (원)
        "rd_capitalized": 0,               # 자산화 항목 부재
        "rd_expensed": 85_070_063_940,     # ETC소계 83,903,950,672 + H&B소계 1,166,113,268
        "rd_subsidy": 786_321_705,         # ETC 정부보조금
        "evidence": "CPA 원문 확정값 — 사업부(ETC·H&B) 성격별 분류, 자산화 부재",
        "source_url": "https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260318000705",
    },
}


def _build_manual_facts(company: str) -> RDFacts | None:
    """CPA 확정값이 등록된 기업이면 그 값으로 RDFacts를 만든다. fetch·LLM을 쓰지 않는다."""
    manual = MANUAL_FACTS.get(company)
    if not manual:
        return None
    facts = RDFacts(
        company=company,
        year=manual["year"],
        rd_total=manual["rd_total"],
        rd_capitalized=manual["rd_capitalized"],
        rd_expensed=manual["rd_expensed"],
        rd_subsidy=manual["rd_subsidy"],
        unit_original="원",  # 확정값은 이미 원 단위 (검증의 단위 화이트리스트 통과)
        fiscal_year=manual["fiscal_year"],
        evidence=manual["evidence"],
        context_mode="CPA확정값",
        context_chars=0,
        source_url=manual.get("source_url", ""),
        raw_values=(manual["rd_total"], manual["rd_capitalized"], manual["rd_expensed"], manual["rd_subsidy"]),
    )
    facts.issues = _validate_facts(facts)
    return facts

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
    """LLM이 채우는 '빈 표'. 환산하지 않은 원본 숫자를 그대로 받는다.

    [단위 일관성] 아래 네 금액(total/capitalized/expensed/subsidy)은 반드시 같은 단위여야
    한다. 한 표 안에서 어떤 값은 '원', 어떤 값은 '천원'으로 섞어 읽으면 안 된다.
    """

    rd_total_raw: float | None = Field(
        default=None,
        description="당기 연구개발비 총액(합계/총계 행). 정부보조금 차감 전. 표에 적힌 숫자 그대로.",
    )
    rd_capitalized_raw: float | None = Field(
        default=None,
        description="개발비(무형자산) 당기 순변동. 발생·상각·손상이 여러 행이면 모두 합산"
        "(상각·손상은 음수). 표에 적힌 숫자 그대로. 괄호·△·- 는 음수. 자산화 항목이 없으면 0.",
    )
    rd_expensed_raw: float | None = Field(
        default=None,
        description="당기 비용 처리된 연구개발비. 판매비와관리비뿐 아니라 제조경비·매출원가에 "
        "계상된 연구개발비가 별도 행으로 있으면 모두 합산할 것. 표에 적힌 숫자 그대로.",
    )
    rd_subsidy_raw: float | None = Field(
        default=None,
        description="당기 정부보조금·국고보조금·외부보조금·외부지원금. 회계처리 내역에 "
        "이런 보조금 행이 여럿 있으면 **모두 합산**할 것. 없으면 0. 표에 적힌 숫자 그대로.",
    )
    unit: str = Field(
        default="",
        description="표의 단위 표기(모든 금액 공통). '원','천원','백만원','억원' 중 하나. 확인 불가 시 빈 문자열.",
    )
    fiscal_year: str = Field(default="", description="이 수치가 속한 회계연도(예: 2025).")
    evidence: str = Field(default="", description="근거가 된 표 이름과 행 이름을 한 줄로 간결히(100자 이내).")


@dataclass
class RDFacts:
    """검증까지 마친 정형 레코드 (원 단위)."""

    company: str
    year: str
    rd_total: int | None
    rd_capitalized: int | None
    rd_expensed: int | None
    rd_subsidy: int | None
    unit_original: str
    fiscal_year: str
    evidence: str
    context_mode: str  # "표추출" | "폴백(섹션전체)"
    context_chars: int
    rcp_no: str = ""
    source_url: str = ""
    source_anomaly: str = ""  # 원문 자체가 어긋난 경우(CPA 확인)의 사유
    raw_values: tuple[float | None, float | None, float | None, float | None] = (None, None, None, None)
    issues: list[str] = field(default_factory=list)

    @property
    def ratio(self) -> float | None:
        if not self.rd_total or self.rd_capitalized is None:
            return None
        return self.rd_capitalized / self.rd_total

    @property
    def passed(self) -> bool:
        return not self.issues

    @property
    def status(self) -> str:
        """PASS / FAIL / 원문이상. 원문이상은 우리 추출은 정확하나 소스 표 자체가 어긋난 경우."""
        if self.source_anomaly:
            return "원문이상"
        return "PASS" if self.passed else "FAIL"


SYSTEM_PROMPT = """당신은 K-IFRS에 정통한 회계 전문가입니다.
DART 사업보고서 발췌에서 연구개발비 관련 수치를 정확히 찾아 보고하는 것이 임무입니다.

[반드시 지킬 것]
1. 표에 적힌 숫자를 **그대로** 보고하세요. 단위 환산을 하지 마세요(환산은 시스템이 합니다).
   - 표에 "1,402,678"이라 적혀 있으면 1402678 로 보고. 1,402,678,000 으로 바꾸지 마세요.
2. **단위 일관성**: 네 금액(총액·자산화·비용·보조금)은 모두 같은 단위의 같은 표에서 읽으세요.
   어떤 값만 '원' 단위 큰 수로, 다른 값은 '천원' 작은 수로 섞어 읽으면 절대 안 됩니다.
3. **음수 주의**: 괄호 (1,234), △1,234, -1,234 는 모두 음수입니다. 반드시 음수로 보고하세요.
4. unit에는 표의 단위 표기를 그대로 적으세요. "(단위: 천원)" → "천원".
5. 근거를 찾지 못하면 추측하지 말고 null로 두세요. 지어내면 안 됩니다.
"""

USER_PROMPT_TEMPLATE = """[기업] {company}
[보고서] {report_nm}

다음 네 수치를 찾아주세요. 이들은 "총액 = 비용처리 + 자산화 (+ 정부보조금)" 관계입니다.

[가장 중요] 네 값을 **하나의 표에서, 같은 단위로** 읽으세요.
대부분 기업은 연구개발비 주석에 '회계처리 내역'이 정리된 표가 하나 있고, 거기에
연구개발비용 합계 / 판매비와관리비 / 제조경비 / 개발비(무형자산) / 정부보조금이
같은 단위로 함께 있습니다. **그 표 하나에서 모두 읽으세요.**
총액은 요약표(백만원)에서, 비용은 상세표(천원)에서 읽는 식으로 표를 넘나들면
단위가 어긋나 값이 오염됩니다. 절대 표를 섞지 마세요.

1. rd_total_raw — 당기 **연구개발비 총액**
   - 연구개발비용 주석의 "합계" 또는 "총계" 행
   - **정부보조금 차감 전** 금액 (차감 전후가 모두 있으면 차감 전을 택할 것)

2. rd_capitalized_raw — 당기 **개발비(무형자산) 순변동**
   - 기본은 당기 새로 자산화한 개발비 발생액
   - [중요] 회계처리 내역에 "개발비(무형자산)"이 여러 행으로 나뉜 경우
     (예: 개발비 발생 / 개발비 상각 / 개발비 손상), **그 행들을 모두 합산**할 것.
     상각·손상은 음수다. 예: 발생 7,980 + 상각 (12,852) + 손상 (1,538) = -6,410
   - **음수(괄호)면 음수로 보고**. 개발비 자산화 항목이 표에 아예 없으면 0

3. rd_expensed_raw — 당기 **비용 처리**된 연구개발비
   - 판매비와관리비 + **제조경비 + 매출원가**에 계상된 연구개발비를 **모두 합산**
   - [사업부 구분] 연구개발비가 사업부(예: ETC, H&B)나 부문으로 나뉘어 있으면
     각 부문의 **소계를 모두 합산**할 것
   - [주의] 회계처리가 '비용/자산' 구분 없이 성격별(인건비·재료비·기타)로만 되어 있고
     개발비 자산화 행이 없으면, 그 소계 전체가 비용이다(자산화는 0).

4. rd_subsidy_raw — 당기 **정부보조금·외부보조금·지원금**
   - 회계처리 내역에 "정부보조금", "국고보조금", "외부보조금", "지원금" 행이 있으면
     **여럿이라도 모두 합산**한 금액 (예: 정부보조금 51,404 + 외부보조금 10,135 = 61,539)
   - 없으면 0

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
    """규칙 기반 검증. LLM 추출이 틀렸을 때 잡아내는 안전망.

    [등식 개정] 32개사 확대 후 CPA 원문 대조로 두 사실이 확인됐다(2026-07-23):
      ① 정부보조금이 총액의 제3구성요소다 → 등식을 '비용+자산+보조금=총액'으로 확장
      ② 개발비(무형자산)가 음수일 수 있다(상각·손상>신규자산화) → 자산화 음수 허용
    """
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
    # 개발비 음수는 정상(순감소)이므로 더 이상 오류로 보지 않는다.

    # 부등식: 자산화액이 총액을 넘을 수 없다 (음수는 당연히 통과)
    if facts.rd_total is not None and facts.rd_capitalized is not None:
        if facts.rd_capitalized > facts.rd_total:
            issues.append("자산화액 > 총액 (정합성 위반)")

    # 등식 검증 — 2단계(정부보조금 회계처리가 기업마다 달라 단일 등식으로는 못 잡는다).
    #  Layer 1: 총액 = 비용 + 자산            (보조금이 총액 밖인 기업. 대부분)
    #  Layer 2: 총액 = 비용 + 자산 + 보조금    (보조금이 총액에 포함된 '차감 전' 기업)
    #  둘 다 불일치해야 진짜 오류로 본다. 이렇게 하면 보조금 이질성으로 인한 거짓 FAIL이 사라지고,
    #  남는 불일치는 순수 추출 오류(비용 과다합산 등)만 걸러진다(2026-07-23 CPA 검토).
    if None not in (facts.rd_total, facts.rd_capitalized, facts.rd_expensed):
        total = facts.rd_total
        base = facts.rd_expensed + facts.rd_capitalized  # type: ignore[operator]
        subsidy = facts.rd_subsidy or 0
        tol = total * EQUATION_TOLERANCE  # type: ignore[operator]
        diff_no_sub = abs(total - base)  # type: ignore[operator]
        diff_with_sub = abs(total - (base + subsidy))  # type: ignore[operator]
        if diff_no_sub > tol and diff_with_sub > tol:
            best = min(diff_no_sub, diff_with_sub)
            pct = best * 100 / total  # type: ignore[operator]
            issues.append(f"등식 불일치: 보조금 유무 모두 불일치 (최소차 {best:,}원, {pct:.1f}%)")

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
    """공시 섹션에서 연구개발비 4개 필드를 추출해 검증까지 마친 레코드를 반환한다."""
    context, mode = _build_context(sections)

    # max_tokens 명시: 한독에서 structured output이 기본 상한(16384)까지 생성하다 파싱 실패했다.
    # 6필드 JSON은 넉넉히 2048로 충분하며, 폭주를 조기 차단한다(2026-07-23).
    llm = ChatOpenAI(model="gpt-4o", temperature=0, max_tokens=2048).with_structured_output(RDFactsRaw)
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
        rd_subsidy=_normalize_unit(raw.rd_subsidy_raw, raw.unit),
        unit_original=raw.unit,
        fiscal_year=raw.fiscal_year,
        evidence=raw.evidence,
        context_mode=mode,
        context_chars=len(context),
        rcp_no=report.get("rcp_no", ""),
        source_url=f"{DART_VIEWER_BASE}/dsaf001/main.do?rcpNo={report.get('rcp_no', '')}",
        raw_values=(raw.rd_total_raw, raw.rd_capitalized_raw, raw.rd_expensed_raw, raw.rd_subsidy_raw),
    )
    facts.issues = _validate_facts(facts)

    # 원문 자체가 어긋난 것으로 CPA가 확인한 건은 '원문이상'으로 분류한다.
    # 등식 불일치가 유일한 문제라면, 추출은 정확하므로 issues를 걷어내고 사유를 기록한다.
    anomaly_key = f"{facts.company}_{facts.year}"
    if anomaly_key in KNOWN_SOURCE_ANOMALIES and facts.issues:
        only_equation_issue = all("등식 불일치" in issue for issue in facts.issues)
        if only_equation_issue:
            facts.source_anomaly = KNOWN_SOURCE_ANOMALIES[anomaly_key]
            facts.issues = []
    return facts


def _fmt_won(value: int | None) -> str:
    return f"{value:,}원" if value is not None else "—"


def _fmt_raw(value: float | None) -> str:
    return f"{value:,.0f}" if value is not None else "—"


def print_result(facts: RDFacts) -> None:
    raw_total, raw_cap, raw_exp, raw_sub = facts.raw_values
    ratio_text = f"{facts.ratio * 100:.1f}%" if facts.ratio is not None else "—"

    print("\n" + "=" * 72)
    print(f"[{facts.company}]  보고서연도 {facts.year} · LLM인식 회계연도 {facts.fiscal_year or '—'}")
    print(f"  입력방식    {facts.context_mode} ({facts.context_chars:,}자)")
    print("-" * 72)
    print(f"  원본 추출   총액 {_fmt_raw(raw_total)} = 비용 {_fmt_raw(raw_exp)} + 자산 {_fmt_raw(raw_cap)} + 보조금 {_fmt_raw(raw_sub)}  (단위: {facts.unit_original or '미확인'})")
    print(f"  원 환산     총액   {_fmt_won(facts.rd_total)}")
    print(f"              비용화 {_fmt_won(facts.rd_expensed)}")
    print(f"              자산화 {_fmt_won(facts.rd_capitalized)}")
    print(f"              보조금 {_fmt_won(facts.rd_subsidy)}")
    print(f"  자산화율    {ratio_text}")
    print(f"  근거        {facts.evidence or '—'}")
    if facts.source_anomaly:
        print(f"  검증        [원문이상] {facts.source_anomaly}")
    elif facts.passed:
        print("  검증        [PASS] 부등식·등식 모두 통과")
    else:
        print(f"  검증        [FAIL] {' / '.join(facts.issues)}")
    print("=" * 72)


CSV_PATH = BASE_DIR / "dart_facts.csv"
FACTS_COLLECTION = "dart_facts"
CSV_FIELDS = [
    "company", "year", "fiscal_year",
    "rd_total", "rd_capitalized", "rd_expensed", "rd_subsidy", "capitalization_ratio",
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
        "rd_subsidy": str(facts.rd_subsidy) if facts.rd_subsidy is not None else "",
        "capitalization_ratio": f"{facts.ratio:.4f}" if facts.ratio is not None else "",
        "unit_original": facts.unit_original,
        "evidence": facts.evidence,
        "source_url": facts.source_url,
        "validation": facts.status,
        "issues": facts.source_anomaly or " / ".join(facts.issues),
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
            f"자산화 {facts.rd_capitalized:,}원, 정부보조금 {facts.rd_subsidy or 0:,}원, "
            f"자산화율 {facts.ratio * 100:.1f}%"  # type: ignore[operator]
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
                    "rd_subsidy": facts.rd_subsidy or 0,
                    "capitalization_ratio": round(facts.ratio, 4),  # type: ignore[arg-type]
                    "unit_original": facts.unit_original,
                    "source": "dart_facts",
                    "section_type": "rd_fact",
                    "source_url": facts.source_url,
                    "source_anomaly": facts.source_anomaly,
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

    # CPA 확정값이 등록된 특수 케이스는 fetch·LLM 없이 즉시 반환(크레딧 절감)
    manual = _build_manual_facts(target.company_name)
    if manual is not None:
        print(f"  [manual] CPA 원문 확정값 사용 (fetch·LLM 스킵)")
        return manual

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
    targets = _resolve_targets()
    print(f"[시작] 연구개발비 정형 추출 (3필드 · {len(targets)}개사 · 관련도 상위 표만)")

    dart_key = os.getenv("DART_API_KEY", "")
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if not dart_key or dart_key == "your_dart_api_key_here":
        print("[error] DART_API_KEY 없음")
        sys.exit(1)
    if not openai_key or openai_key == "your_openai_api_key_here":
        print("[error] OPENAI_API_KEY 없음")
        sys.exit(1)

    results: list[RDFacts] = []
    for target in targets:
        facts = run_for_company(dart_key, target)
        if facts:
            results.append(facts)
            print_result(facts)

    # 표준 스키마 비교표 — "양식이 달라도 같은 축에서 비교되는가"가 이 PoC의 핵심 질문
    print("\n\n[요약] 표준 스키마 비교표")
    print("-" * 104)
    print(f"{'기업':<18}{'연구개발비 총액':>19}{'비용화':>18}{'자산화':>18}{'보조금':>15}{'자산화율':>8}{'검증':>6}")
    print("-" * 104)
    for facts in results:
        ratio_text = f"{facts.ratio * 100:.1f}%" if facts.ratio is not None else "—"
        print(
            f"{facts.company:<18}{_fmt_won(facts.rd_total):>19}{_fmt_won(facts.rd_expensed):>18}"
            f"{_fmt_won(facts.rd_capitalized):>18}{_fmt_won(facts.rd_subsidy):>15}{ratio_text:>8}{facts.status:>8}"
        )
    print("-" * 104)

    passed = sum(1 for f in results if f.status == "PASS")
    anomaly = sum(1 for f in results if f.status == "원문이상")
    failed = sum(1 for f in results if f.status == "FAIL")
    table_mode = sum(1 for f in results if f.context_mode == "표추출")
    avg_chars = sum(f.context_chars for f in results) // max(len(results), 1)
    print(f"\n[완료] {len(results)}/{len(targets)}건 추출 · PASS {passed} · 원문이상 {anomaly} · FAIL {failed}")
    print(f"       표추출 경로 {table_mode}건 / 폴백 {len(results) - table_mode}건 · 평균 컨텍스트 {avg_chars:,}자")

    # 저장: CSV가 원본(SSOT), 컬렉션은 검색용 파생본
    if results:
        print("\n[저장] 정형 레코드 기록")
        save_to_csv(results)
        save_to_collection(results)

    print("\n※ 수치를 DART 원문과 대조해 주세요. 특히 FAIL 항목은 원인 확인이 필요합니다.")


if __name__ == "__main__":
    main()
