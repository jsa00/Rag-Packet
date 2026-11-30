# Rag-Packet

엔터프라이즈 환경을 가정한 **RAG(Retrieval-Augmented Generation) 통합 시스템 구축 및 정량 평가** 과제 저장소입니다.
FastAPI · LangChain · PGVector 기반으로 공통 인프라 위에 사내 규정 챗봇, 하이브리드 상품 추천, RAGAS 평가 시스템을 단계별로 구현합니다.

| 단계 | 과제 | 엔드포인트 | 상태 |
|---|---|---|---|
| 1 | 공통 인프라 및 애플리케이션 뼈대 구축 | (lifespan · 전역 예외 처리) | ✅ 완료 |
| 2 | 임베딩을 이용한 사내 규정 챗봇 | `/v1/chatbot/*` | ✅ 완료 |
| 3 | 고객 활동 로그 기반 하이브리드 상품 추천 | `/v1/recommend/*` | ✅ 완료 |
| 4 | RAGAS 기반 RAG 정량 평가 및 회귀 검증 | `/v1/evaluations/*` | ⏳ 예정 |

---

## 🛠 기술 스택

- **Language / Package**: Python 3.13, uv (`package = false`)
- **API**: FastAPI, Uvicorn, Pydantic v2
- **LLM / RAG**: LangChain (`init_chat_model`), OpenAI (`gpt-6-luna`, `text-embedding-3-small`)
- **Vector DB**: PostgreSQL 17 + pgvector (`langchain-postgres` PGVector, 코사인 거리, JSONB 메타데이터)
- **기타**: rank-bm25, RAGAS, datasets

## 📁 프로젝트 구조

```
Rag-Packet/
├── docs/img/                     # README·PR용 실행 캡처
└── rag-enterprise-api/
    ├── .env.example              # 환경변수 예시 (복사해서 .env 생성, 실제 값은 커밋 금지)
    ├── data/                     # 샘플 규정 문서(lifespan이 생성), 상품 카탈로그 korean_products.json
    ├── pyproject.toml / uv.lock
    └── src/
        ├── main.py               # 앱 진입점: lifespan, 예외 핸들러·라우터 등록
        ├── shared/core/          # [과제 1] 공통 인프라
        │   ├── config.py         #   .env 기반 설정
        │   ├── logger.py         #   전역 로거
        │   ├── schemas.py        #   제네릭 표준 응답 APIResponse[T]
        │   ├── exceptions.py     #   SharedException 계열 커스텀 예외
        │   ├── exception_handlers.py  # 3단계 전역 예외 처리기
        │   └── vector_store.py   #   LLM·임베딩·PGVector·DB 커넥션 팩토리
        ├── chatbot/              # [과제 2] 사내 규정 챗봇
        ├── recommend/            # [과제 3] 하이브리드 상품 추천
        └── evaluation/           # [과제 4] RAGAS 평가
```

## 🚀 실행 방법

**1. PGVector 컨테이너 실행** (최초 1회 생성, 이후 `docker start rag-pgvector`)

`<DB 사용자>`, `<DB 비밀번호>`, `<DB 이름>`은 직접 정한 값으로 바꿔서 실행합니다.

```bash
docker run -d --name rag-pgvector \
  -e POSTGRES_USER=<DB 사용자> -e POSTGRES_PASSWORD=<DB 비밀번호> -e POSTGRES_DB=<DB 이름> \
  -p 5433:5432 -v rag_pgvector_data:/var/lib/postgresql/data \
  pgvector/pgvector:pg17
```

**2. 환경변수 설정**

`rag-enterprise-api/.env.example`을 복사해 `.env`를 만들고, `<...>` 자리에 본인 값(OpenAI API 키, 1단계에서 정한 DB 정보)을 채웁니다.

```bash
cd rag-enterprise-api
cp .env.example .env
```

> `.env`에는 API 키와 DB 비밀번호가 들어가므로 `.gitignore`로 커밋에서 제외되어 있습니다.

**3. 의존성 설치 및 서버 실행** — 반드시 `rag-enterprise-api` 폴더에서 실행

```bash
uv sync
uv run uvicorn main:app --app-dir src --reload
```

Swagger UI: http://127.0.0.1:8000/docs

---

## 1️⃣ 공통 인프라 및 애플리케이션 뼈대 구축

### 구현 내용

| 구현 항목 | 설명 |
|---|---|
| 환경 설정 | `config.py`에서 `.env`를 읽어 LLM(`reasoning_effort=low`)·임베딩 모델·DB 접속 정보·컬렉션명 관리, `logger.py`는 `force=True`로 전역 로그 포맷 고정 |
| 추상 인터페이스 팩토리 | `get_llm()` → `BaseChatModel`, `get_embeddings()` → `Embeddings`, `get_vector_store()` → `VectorStore`(코사인 거리, `use_jsonb=True`), `get_raw_db_connection()` → `DBConnection`(Protocol) |
| 표준 응답 스키마 | 제네릭 `APIResponse[T]` (`success`, `code`, `message`, `errors`, `data`, `responded_at`)와 `ok()` / `fail()` 생성 메서드 |
| 전역 예외 처리 | ① `SharedException`(비즈니스 예외) ② `RequestValidationError`(필드별 에러 매핑 후 422) ③ 미처리 예외(500) — 모두 `APIResponse.fail` 형식으로 응답 |
| 수명주기 관리 | `lifespan`에서 서버 시작 시 샘플 규정 문서 생성 및 PGVector 컬렉션(`company_policies`, `product_catalog`) 초기화 |

### 실행 결과

**서버 시작 시 lifespan 초기화 로그**

![lifespan 초기화 로그](docs/img/01_infra/lifespan_log.png)

**입력값 검증 실패(422) — `APIResponse.fail` 형식 응답**

`top_k`의 허용 범위(1~10)를 벗어난 값을 보내면 필드별 에러가 `errors`에 정리되어 반환됩니다.

![422 검증 실패 응답](docs/img/01_infra/validation_422.png)

---

## 2️⃣ 임베딩을 이용한 사내 규정 챗봇 시스템

### 구현 내용

| 구현 항목 | 설명 |
|---|---|
| 청킹 전략 비교 | `RecursiveCharacterTextSplitter` + 계층적 구분자(`"\n\n"` → `"\n"` → `". "` → `" "` → `""`)로 small·large 청크 크기별 분할 결과(청크 수·샘플) 비교 |
| 메타데이터 · 증분 적재 | 청크마다 `PolicyMetadata`(doc_id·department·page·chunk_index·content_hash) 부여, `_fetch_existing_hashes`로 기존 SHA-256 해시를 조회해 신규·변경 청크만 PGVector에 적재 |
| 커스텀 ID | `{doc_id}_{chunk_index}_{content_hash[:8]}` 형식으로 중복 적재 방지 |
| 부서 필터 검색 | `department` `$eq` JSONB Pre-filtering + `similarity_score_threshold`(유사도 임계치) Retriever |
| 출처 기반 답변 | 번호를 붙인 문맥을 주입하고 `with_structured_output(CitedAnswerOutput)`으로 인용 번호가 달린 답변 생성, 실제 인용한 번호만 출처로 매핑 |

| Method | Endpoint | 설명 |
|---|---|---|
| POST | `/v1/chatbot/chunks/preview` | 청킹 크기 전략별 분할 결과 비교 |
| POST | `/v1/chatbot/documents/index` | 문서 청킹 및 SHA-256 해시 기반 증분 적재 |
| POST | `/v1/chatbot/ask` | 부서 필터 검색 + 출처 표기 답변 생성 |

### 실행 결과

**① 청킹 전략 비교 — `/v1/chatbot/chunks/preview`**

같은 문서를 100자 기준으로 자르면 조항별 2개, 500자 기준으로 자르면 1개 청크가 됩니다.

![청킹 전략 비교](docs/img/02_chatbot/01_chunks_preview.png)

**② 문서 증분 적재 1차 호출 — `/v1/chatbot/documents/index`**

처음 적재하므로 모든 청크가 신규로 저장됩니다. (`inserted_chunks: 1`)

![증분 적재 1차](docs/img/02_chatbot/02_index_1st.png)

**③ 같은 문서 재호출 — 해시가 같은 청크는 스킵**

내용이 바뀌지 않았으므로 임베딩 API를 호출하지 않고 전부 건너뜁니다. (`skipped_chunks: 1`)

![증분 적재 재호출 스킵](docs/img/02_chatbot/03_index_2nd_skipped.png)

**④ 다른 부서 문서 적재 (정보보안팀)**

![보안 가이드 적재](docs/img/02_chatbot/04_index_security.png)

**⑤ 부서 필터 질의응답 — 인사팀**

답변 문장 끝에 인용 번호 `[1]`이 붙고, 실제 인용한 문서만 `citations`로 반환됩니다.

![인사팀 질의응답](docs/img/02_chatbot/05_ask_hr.png)

**⑥ 부서 필터 질의응답 — 정보보안팀**

![정보보안팀 질의응답](docs/img/02_chatbot/06_ask_security.png)

---

## 3️⃣ 고객 활동 로그 기반 하이브리드 상품 추천 시스템

### 구현 내용

| 구현 항목 | 설명 |
|---|---|
| 배치 증분 적재 | `data/korean_products.json`(1,000건)을 본문(`page_content`: 모델코드·스펙·설명·리뷰)과 메타데이터(`KoreanProductMetadata`)로 변환, 이미 저장된 `product_id`는 건너뛰고 100건 단위로 나눠 적재 |
| 모델코드 토크나이저 · BM25 | 하이픈·슬래시를 보존하고 하이픈 모델코드는 조각 토큰(`16zd90sp-kr0193` → `16zd90sp`, `kr0193`)을 추가하는 토크나이저 + `BM25Okapi` 키워드 검색 |
| 하이브리드 RRF | BM25 순위와 PGVector 코사인 유사도 순위를 `가중치 × 1 / (k + 순위)` 가중치 RRF 수식으로 결합, 카테고리(`$eq`)·예산(`$lte`) JSONB Pre-filtering |
| Query Rewrite | 고객 활동 로그(최근 검색·클릭·관심 카테고리·예산)를 LLM으로 분석해 BM25용 `keyword_query`와 벡터용 `semantic_query`로 이원화 변환 |
| Re-ranking | 1차 후보를 LLM이 고객 요청과 세부 대조해 재정렬하고, 1줄 압축 스펙과 활동 로그·리뷰 기반 추천 사유 생성 |

| Method | Endpoint | 설명 |
|---|---|---|
| POST | `/v1/recommend/catalog/sync` | 상품 카탈로그 1,000건 배치 증분 적재 |
| POST | `/v1/recommend/search/hybrid` | BM25 + PGVector 가중치 RRF 하이브리드 검색 |
| POST | `/v1/recommend/personalized` | Query Rewrite → 하이브리드 검색 → Re-ranking 개인화 추천 |

### 실행 결과

**① 카탈로그 동기화 서버 로그 — 1차 1,000건 배치 적재 → 2차 전부 스킵**

1차 호출에서 100건씩 10번 나눠 적재하고, 2차 호출에서는 배치 적재 로그 없이 바로 응답합니다.

![카탈로그 동기화 로그](docs/img/03_recommend/01_sync_log.png)

**② `/v1/recommend/catalog/sync` 1차 호출 — 1,000건 신규 적재**

![카탈로그 동기화 1차](docs/img/03_recommend/02_sync_1st.png)

**③ 같은 파일로 재호출 — 1,000건 전부 스킵**

이미 저장된 `product_id`와 비교해 임베딩 API를 호출하지 않습니다. (`skipped_existing_count: 1000`)

![카탈로그 동기화 재호출](docs/img/03_recommend/03_sync_2nd_skipped.png)

**④ 하이브리드 검색 — `/v1/recommend/search/hybrid`**

같은 라인업 파생 모델이 14개 있지만, 질의한 모델코드 `16ZD90SP-KR0193`이 BM25 1위로 잡혀 최종 RRF 1위에 오릅니다.
벡터 검색만으로는 4위였던 상품이 하이브리드 결합으로 1위가 된 결과입니다.

![하이브리드 검색](docs/img/03_recommend/04_hybrid.png)

**⑤ 활동 로그 기반 개인화 추천 — `/v1/recommend/personalized`**

활동 로그가 키워드·시맨틱 질의로 이원화되고, 재정렬된 추천마다 1줄 압축 스펙과 활동 로그·구매자 리뷰를 근거로 한 추천 사유가 붙습니다.

![개인화 추천](docs/img/03_recommend/05_personalized.png)

---

## 4️⃣ RAGAS 기반 RAG 정량 평가 및 회귀 검증 시스템

> 진행 예정
