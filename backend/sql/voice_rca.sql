-- =====================================================================
-- Voice RCA queries (PostgreSQL) over the voice_turns table.
-- Each query answers one question you ask when a voice call goes wrong.
-- Change the time window in each WHERE clause as needed.
-- =====================================================================


-- Q1. Is it one call or a pattern?
-- Failure rate per day, split by status. A spike on one day = incident;
-- a flat non-zero rate = systematic problem.
SELECT date_trunc('day', created_at)                         AS day,
       count(*)                                               AS turns,
       count(*) FILTER (WHERE status = 'failed')              AS failed,
       count(*) FILTER (WHERE status = 'degraded')            AS degraded,
       round(100.0 * count(*) FILTER (WHERE status <> 'ok') / count(*), 1) AS bad_pct
FROM voice_turns
WHERE created_at > now() - interval '14 days'
GROUP BY 1
ORDER BY 1;


-- Q2. Which stage breaks, and how?
SELECT failed_stage,
       error_type,
       count(*)                          AS turns,
       min(created_at)                   AS first_seen,
       max(created_at)                   AS last_seen,
       (array_agg(error_message ORDER BY created_at DESC))[1] AS latest_error
FROM voice_turns
WHERE status <> 'ok'
  AND created_at > now() - interval '7 days'
GROUP BY failed_stage, error_type
ORDER BY turns DESC;


-- Q3. Where does the time go? p50 / p95 latency per stage.
SELECT stage,
       count(ms)                                                     AS n,
       percentile_cont(0.5)  WITHIN GROUP (ORDER BY ms)::int         AS p50_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY ms)::int         AS p95_ms,
       max(ms)                                                       AS max_ms
FROM voice_turns,
     LATERAL (VALUES ('decode', decode_ms), ('stt', stt_ms), ('retrieval', retrieval_ms),
                     ('rerank', rerank_ms), ('llm', llm_ms), ('tts', tts_ms),
                     ('total', total_ms)) AS s(stage, ms)
WHERE ms IS NOT NULL
  AND created_at > now() - interval '7 days'
GROUP BY stage
ORDER BY p95_ms DESC;


-- Q4. Slowest turns and the stage that dominated each one.
SELECT id, created_at, total_ms, injected_fault,
       (SELECT s FROM (VALUES ('stt', stt_ms), ('retrieval', retrieval_ms), ('rerank', rerank_ms),
                              ('llm', llm_ms), ('tts', tts_ms)) AS v(s, ms)
        ORDER BY ms DESC NULLS LAST LIMIT 1)                   AS slowest_stage,
       stt_ms, retrieval_ms, rerank_ms, llm_ms, tts_ms
FROM voice_turns
WHERE total_ms IS NOT NULL
ORDER BY total_ms DESC
LIMIT 20;


-- Q5. Does bad transcription cause "NOT FOUND" answers?
-- Buckets Whisper confidence (avg_logprob) and shows how often each bucket
-- ends in a not_found answer or weak retrieval. If not_found_pct climbs as
-- confidence drops, the root cause is STT, not retrieval or the LLM.
SELECT CASE
         WHEN stt_avg_logprob >= -0.5 THEN '1 clean (>= -0.5)'
         WHEN stt_avg_logprob >= -1.0 THEN '2 shaky (-1.0..-0.5)'
         ELSE                              '3 poor (< -1.0)'
       END                                                         AS stt_confidence,
       count(*)                                                    AS turns,
       round(100.0 * count(*) FILTER (WHERE answer_type = 'not_found') / count(*), 1) AS not_found_pct,
       round(avg(top_score)::numeric, 3)                           AS avg_top_score
FROM voice_turns
WHERE stt_avg_logprob IS NOT NULL
  AND answer_type IS NOT NULL
GROUP BY 1
ORDER BY 1;


-- Q6. Same question, by detected language (e.g. Hindi vs English).
SELECT coalesce(stt_language, 'unknown')                         AS language,
       count(*)                                                    AS turns,
       round(avg(stt_avg_logprob)::numeric, 3)                     AS avg_logprob,
       round(avg(stt_language_prob)::numeric, 3)                   AS avg_lang_conf,
       round(100.0 * count(*) FILTER (WHERE answer_type = 'not_found') / count(*), 1) AS not_found_pct,
       round(100.0 * count(*) FILTER (WHERE status <> 'ok') / count(*), 1)            AS bad_pct
FROM voice_turns
GROUP BY 1
ORDER BY turns DESC;


-- Q7. "NOT FOUND" answers: was it retrieval or transcription?
--   retrieved_count = 0          -> retrieval found nothing (index / filter problem)
--   low stt_avg_logprob          -> question was probably misheard
--   otherwise                    -> docs really don't contain it, or prompt too strict
SELECT id, created_at, injected_fault, transcript, retrieved_count, top_score,
       stt_avg_logprob,
       CASE
         WHEN retrieved_count = 0          THEN 'retrieval: nothing returned'
         WHEN stt_avg_logprob < -1.0       THEN 'stt: likely misheard'
         ELSE                                   'content gap or strict prompt'
       END AS likely_cause,
       answer
FROM voice_turns
WHERE answer_type = 'not_found'
ORDER BY created_at DESC
LIMIT 50;


-- Q8. Check the injected faults land where expected (sanity check for the setup).
SELECT coalesce(injected_fault, 'none') AS fault,
       status, coalesce(failed_stage, '-') AS failed_stage,
       answer_type,
       count(*) AS turns
FROM voice_turns
GROUP BY 1, 2, 3, 4
ORDER BY 1, turns DESC;
