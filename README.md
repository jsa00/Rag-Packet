# Rag-Packet

엔터프라이즈 환경을 가정한 **RAG(Retrieval-Augmented Generation) 통합 시스템 구축 및 정량 평가** 과제 저장소입니다.
FastAPI · LangChain · PGVector 기반으로 공통 인프라 위에 사내 규정 챗봇, 하이브리드 상품 추천, RAGAS 평가 시스템을 단계별로 구현합니다.

| 단계 | 과제 | 엔드포인트 | 상태 |
|---|---|---|---|
| 1 | 공통 인프라 및 애플리케이션 뼈대 구축 | (lifespan · 전역 예외 처리) | ✅ 완료 |
| 2 | 임베딩을 이용한 사내 규정 챗봇 | `/v1/chatbot/*` | ✅ 완료 |
| 3 | 고객 활동 로그 기반 하이브리드 상품 추천 | `/v1/recommend/*` | ✅ 완료 |
| 4 | RAGAS 기반 RAG 정량 평가 및 회귀 검증 | `/v1/evaluations/*` | ✅ 완료 (회귀 검증 한계 분석 포함) |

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

### 구현 내용

| 구현 항목 | 설명 |
|---|---|
| Golden QA · 파이프라인 수집 | 질의 유형별(exact_keyword · single_hop · multi_hop) 평가셋을 `data/eval_golden_dataset.json`에서 로드(없으면 생성), `vector_only`(Baseline)와 `hybrid_rerank`(Improved) 모드별 검색 문맥(`contexts`)·답변(`answer`) 수집 |
| 공정 비교 구조 | 두 모드는 **검색 방식만 다르고 답변은 같은 프롬프트로 생성**, hybrid의 문맥은 Re-ranking 순서 그대로 사용 → 지표 차이가 검색 개선 효과만 반영 |
| RAGAS 4대 지표 | `LangchainLLMWrapper`·`LangchainEmbeddingsWrapper` + HuggingFace `Dataset`(question·contexts·answer·ground_truth)으로 context_precision · context_recall · faithfulness · answer_relevancy 측정, 측정 실패(NaN)는 0.0으로 정리 |
| 실패 원인 진단 | 임계치(기본 0.7) 대조로 검색 → 환각 → 적합도 순서로 `RETRIEVAL_FAILURE` / `HALLUCINATION_FAILURE` / `IRRELEVANT_ANSWER` / `PASS` 판정 및 처방전 반환 |
| 회귀 검증 | 두 모드 평균 지표의 개선 폭(`improvement_delta`)을 계산하고, 모든 지표가 허용 오차(-0.02) 이상이면 `regression_passed: true` |

| Method | Endpoint | 설명 |
|---|---|---|
| GET | `/v1/evaluations/dataset` | Golden QA 평가셋 조회 |
| POST | `/v1/evaluations/run` | 지정 파이프라인 RAGAS 평가 + 실패 원인 진단 |
| POST | `/v1/evaluations/regression` | Baseline 대비 Improved 회귀 검증 리포트 |

### 실행 결과

**① Golden QA 평가셋 — `/v1/evaluations/dataset`**

![Golden QA 평가셋](docs/img/04_evaluation/01_dataset.png)

**② vector_only 평가 — `/v1/evaluations/run`**

순수 벡터 검색만 쓰는 Baseline에서 QA-003(multi_hop)의 정답 모델이 검색되지 않아 `context_recall: 0.0` → **`RETRIEVAL_FAILURE`**로 진단되고, BM25·Pre-filtering 처방전이 반환됩니다.

![vector_only 평가](docs/img/04_evaluation/02_run_vector_only.png)

**③ 회귀 검증 — `/v1/evaluations/regression`**

![회귀 검증](docs/img/04_evaluation/03_regression.png)

### ⚠️ 회귀 검증 결과와 한계 분석

이 환경에서는 `regression_passed: true`를 재현하지 못했습니다. 평가 시스템(수집 · 측정 · 진단 · 회귀 판정)은 정상 동작하지만, 실행 조건 때문에 Improved 파이프라인의 개선 폭이 측정되지 않았습니다.

**실행별 `improvement_delta` (같은 코드 반복 실행)**

| 실행 | context_precision | context_recall | faithfulness | answer_relevancy | regression_passed |
|---|---|---|---|---|---|
| 1회 | -0.0556 | 0.0 | +0.0310 | -0.0498 | false |
| 2회 | 0.0 | 0.0 | -0.0231 | -0.0811 | false |
| 3회 (캡처) | -0.0556 | 0.0 | -0.0592 | -0.1404 | false |

**원인**

1. **채점 LLM의 temperature 제약** — RAGAS는 채점 시 temperature를 0.01·0.3으로 바꿔 호출하는데, 사용 모델(`gpt-6-luna`, 추론 모델)은 기본값 1만 허용해 그대로는 채점이 전부 실패(400 에러, 지표 NaN)합니다. `bypass_temperature=True`로 우회했지만 채점이 temperature 1로 돌아 **같은 입력도 실행마다 점수가 ±0.05 안팎으로 흔들립니다.** 통과 기준(-0.02)보다 흔들림이 큽니다.
2. **평가셋이 작고 Baseline이 이미 강함** — 문항이 3개뿐이고, QA-001·QA-002는 순수 벡터 검색으로도 정답 상품을 찾습니다(context_recall 1.0). 하이브리드가 더 올라갈 여지가 거의 없어 차이가 노이즈에 묻힙니다.
3. **QA-003 정답이 특정 모델에 고정됨** — 정답이 45만원 이하 TS4 모델 17개 중 임의의 2개(`KR0032`, `KR0064`)를 지목하므로, 두 파이프라인 모두 다른 적합 모델을 찾으면 recall이 0이 됩니다.

**구현 중 바로잡은 점**

- 튜터님 원본 코드 그대로 실행 시 위 1번 때문에 4개 지표가 모두 `null`이 되고, NaN 비교(`NaN < 0.7`은 항상 False) 때문에 **지표 없이 전 문항이 `PASS`로 오판**되는 문제를 확인해 NaN → 0.0 처리를 추가했습니다.
- QA-002 정답의 `27UQ850V-KR0058`은 KVM 스위치가 없는 모델이라 정답에서 제외했습니다(질문 조건을 모두 만족하는 모델은 `KR0002` 하나).
- hybrid 모드가 RRF 순서의 문맥과 Re-ranking 결과 답변을 섞어 쓰던 구조를 같은 순서로 맞추고, 두 모드의 답변 생성 방식을 통일했습니다.

**개선 방향** — 평가셋을 질의 유형별로 늘려 노이즈를 줄이고, 벡터 검색만으로는 구분하기 어려운 파생 모델·예산 조건 문항을 추가하며, temperature를 지정할 수 있는 채점 전용 모델을 따로 두는 방식을 고려할 수 있습니다.
