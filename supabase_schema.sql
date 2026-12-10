-- Ativa a extensão pgvector, essencial para a busca semântica
CREATE EXTENSION IF NOT EXISTS vector;

-- Tabela global de Documentos para o RAG Institucional (3072 dimensões nativas do gemini-embedding-001)
CREATE TABLE IF NOT EXISTS documents (
    id bigserial PRIMARY KEY,
    content text,
    metadata jsonb,
    embedding vector(3072)
);

-- Tabela de Histórico de Mensagens do LangChain (PostgresChatMessageHistory)
CREATE TABLE IF NOT EXISTS chat_memory (
    id serial PRIMARY KEY,
    session_id text NOT NULL,
    message jsonb NOT NULL,
    created_at timestamptz DEFAULT now()
);

-- Tabela auxiliar para mapeamento do UUID LangChain com o ID Numérico do Telegram
CREATE TABLE IF NOT EXISTS chat_mapping (
    uuid_session_id text PRIMARY KEY,
    telegram_chat_id bigint NOT NULL,
    created_at timestamptz DEFAULT now()
);

-- ============================================================================
-- ÍNDICES DE ESCALABILIDADE E PERFORMANCE (GIN, B-TREE E HNSW)
-- ============================================================================

-- 1. Índice GIN para Full-Text Search em Português na tabela documents
CREATE INDEX IF NOT EXISTS idx_documents_content_fts
ON documents
USING gin (to_tsvector('portuguese'::regconfig, COALESCE(content, '')));

-- 2. Índice GIN para consultas administrativas em metadata (source, chunk_index)
CREATE INDEX IF NOT EXISTS idx_documents_metadata_gin
ON documents
USING gin (metadata);

-- 3. Índice B-Tree composto para leitura rápida de histórico por sessão e recuperação no boot
CREATE INDEX IF NOT EXISTS idx_chat_memory_session_id_id_desc
ON chat_memory (session_id, id DESC);

-- 4. Índice HNSW para busca vetorial rápida (usa halfvec(3072) para vetores de 3072 dimensões do gemini-embedding-001)
DO $$
DECLARE
    sample_dims int;
BEGIN
    SELECT vector_dims(embedding) INTO sample_dims
    FROM documents
    WHERE embedding IS NOT NULL
    LIMIT 1;

    IF sample_dims IS NULL OR sample_dims = 3072 THEN
        EXECUTE 'CREATE INDEX IF NOT EXISTS idx_documents_embedding_hnsw ON documents USING hnsw ((embedding::halfvec(3072)) halfvec_cosine_ops)';
    ELSIF sample_dims <= 2000 THEN
        EXECUTE 'CREATE INDEX IF NOT EXISTS idx_documents_embedding_hnsw ON documents USING hnsw (embedding vector_cosine_ops)';
    END IF;
EXCEPTION
    WHEN OTHERS THEN
        RAISE NOTICE 'Aviso: Índice HNSW não pôde ser criado automaticamente (%). A busca vetorial seguirá operacional.', SQLERRM;
END $$;

-- ============================================================================
-- BUSCA HÍBRIDA ESCALÁVEL COM RECIPROCAL RANK FUSION (RRF)
-- ============================================================================

-- Remove assinaturas anteriores de match_documents para evitar ambiguidade de sobrecarga (PGRST203) no PostgREST
DO $$
DECLARE
    func_sig text;
BEGIN
    FOR func_sig IN
        SELECT oid::regprocedure::text
        FROM pg_proc
        WHERE proname = 'match_documents'
          AND pronamespace = 'public'::regnamespace
    LOOP
        EXECUTE 'DROP FUNCTION IF EXISTS ' || func_sig;
    END LOOP;
END $$;

-- Função auxiliar de busca vetorial otimizada para acionar o índice HNSW diretamente
CREATE OR REPLACE FUNCTION match_vector_candidates(
    query_embedding vector,
    candidate_limit int DEFAULT 40
)
RETURNS TABLE (
    id int8,
    vec_similarity float,
    rank bigint
)
LANGUAGE plpgsql
STABLE
AS $$
BEGIN
    IF vector_dims(query_embedding) = 3072 THEN
        RETURN QUERY
        SELECT
            sub.id,
            (1.0 - sub.dist)::float AS vec_similarity,
            ROW_NUMBER() OVER (ORDER BY sub.dist) AS rank
        FROM (
            SELECT
                d.id,
                (d.embedding::halfvec(3072)) <=> (query_embedding::halfvec(3072)) AS dist
            FROM documents d
            WHERE d.embedding IS NOT NULL
            ORDER BY (d.embedding::halfvec(3072)) <=> (query_embedding::halfvec(3072))
            LIMIT candidate_limit
        ) sub;
    ELSE
        RETURN QUERY
        SELECT
            sub.id,
            (1.0 - sub.dist)::float AS vec_similarity,
            ROW_NUMBER() OVER (ORDER BY sub.dist) AS rank
        FROM (
            SELECT
                d.id,
                d.embedding <=> query_embedding AS dist
            FROM documents d
            WHERE d.embedding IS NOT NULL
            ORDER BY d.embedding <=> query_embedding
            LIMIT candidate_limit
        ) sub;
    END IF;
END;
$$;

-- Procedure RPC principal de Busca Híbrida (FTS Flexível + Semântica Vetorial via RRF)
CREATE OR REPLACE FUNCTION match_documents(
    query_text text,
    query_embedding vector,
    match_count int DEFAULT 4,
    min_similarity float DEFAULT 0.48
)
RETURNS TABLE (
    id int8,
    content text,
    metadata jsonb,
    similarity float
)
LANGUAGE plpgsql
STABLE
AS $$
#variable_conflict use_column
DECLARE
    -- Constante k recomendada para o cálculo do Reciprocal Rank Fusion
    rrf_k int := 60;
    -- Janela ampliada de candidatos por braço antes da fusão (evita corte prematuro)
    candidate_limit int := GREATEST(match_count * 10, 40);
    -- Piso reduzido quando há confirmação simultânea de palavra-chave + semântica
    hybrid_floor float := GREATEST(min_similarity - 0.10, 0.35);
    tsq_strict tsquery;
    tsq_flex tsquery;
    plain_tsq_text text;
BEGIN
    -- Query estrita (AND/frases) e query flexível (OR entre radicais relevantes sem stopwords)
    tsq_strict := websearch_to_tsquery('portuguese'::regconfig, COALESCE(query_text, ''));
    plain_tsq_text := plainto_tsquery('portuguese'::regconfig, COALESCE(query_text, ''))::text;

    IF plain_tsq_text IS NOT NULL AND plain_tsq_text <> '' THEN
        BEGIN
            tsq_flex := replace(plain_tsq_text, ' & ', ' | ')::tsquery;
        EXCEPTION
            WHEN OTHERS THEN
                tsq_flex := tsq_strict;
        END;
    ELSE
        tsq_flex := NULL;
    END IF;

    RETURN QUERY
    -- 1. Braço Lexical (acelera via índice GIN idx_documents_content_fts; dá bônus 2x se bater todos os termos, mas aceita match parcial OR)
    WITH fts_matches AS (
        SELECT
            d.id,
            (
                CASE
                    WHEN tsq_strict IS NOT NULL
                         AND tsq_strict::text <> ''
                         AND to_tsvector('portuguese'::regconfig, COALESCE(d.content, '')) @@ tsq_strict
                    THEN 2.0 * ts_rank_cd(to_tsvector('portuguese'::regconfig, COALESCE(d.content, '')), tsq_strict, 32)
                    ELSE 0.0
                END
                + ts_rank_cd(to_tsvector('portuguese'::regconfig, COALESCE(d.content, '')), tsq_flex, 32)
            ) AS fts_score
        FROM documents d
        WHERE tsq_flex IS NOT NULL
          AND to_tsvector('portuguese'::regconfig, COALESCE(d.content, '')) @@ tsq_flex
        ORDER BY fts_score DESC
        LIMIT candidate_limit
    ),
    fts_search AS (
        SELECT
            fm.id,
            ROW_NUMBER() OVER (ORDER BY fm.fts_score DESC) AS rank
        FROM fts_matches fm
    ),
    -- 2. Braço Semântico Vetorial (acelera via índice HNSW idx_documents_embedding_hnsw)
    vector_search AS (
        SELECT
            vc.id,
            vc.vec_similarity,
            vc.rank
        FROM match_vector_candidates(query_embedding, candidate_limit) vc
    ),
    -- 3. Fusão RRF com FULL OUTER JOIN e trava de relevância mínima contra ruído/alucinação
    rrf_scored AS (
        SELECT
            COALESCE(fts.id, vec.id) AS doc_id,
            (
                COALESCE(1.0 / (rrf_k + fts.rank), 0.0) +
                COALESCE(1.0 / (rrf_k + vec.rank), 0.0)
            )::float AS rrf_score
        FROM fts_search fts
        FULL OUTER JOIN vector_search vec ON fts.id = vec.id
        WHERE
            -- Match duplo (palavra-chave + semântica acima do piso híbrido)
            (fts.id IS NOT NULL AND vec.id IS NOT NULL AND vec.vec_similarity >= hybrid_floor)
            -- Match puramente semântico (sinônimos rurais sem palavra exata, acima do piso estrito)
            OR (vec.id IS NOT NULL AND vec.vec_similarity >= min_similarity)
            -- Match lexical completo (todos os termos técnicos presentes no trecho)
            OR (
                fts.id IS NOT NULL
                AND tsq_strict IS NOT NULL
                AND tsq_strict::text <> ''
                AND EXISTS (
                    SELECT 1 FROM documents d2
                    WHERE d2.id = fts.id
                      AND to_tsvector('portuguese'::regconfig, COALESCE(d2.content, '')) @@ tsq_strict
                )
            )
    )
    -- 4. Retorno Final ordenado pelo score RRF
    SELECT
        d.id,
        d.content,
        d.metadata,
        rrf.rrf_score AS similarity
    FROM rrf_scored rrf
    JOIN documents d ON d.id = rrf.doc_id
    ORDER BY rrf.rrf_score DESC
    LIMIT match_count;
END;
$$;
