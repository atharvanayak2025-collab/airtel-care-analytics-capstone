-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
    ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t ON t.agent_id = a.agent_id
WHERE t.agent_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing_subscribers AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router_subscribers AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'router'
)
SELECT
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subscribers
        UNION ALL
        SELECT subscriber_id FROM router_subscribers
    )) AS n_union_all,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subscribers
        UNION
        SELECT subscriber_id FROM router_subscribers
    )) AS n_union,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subscribers
        INTERSECT
        SELECT subscriber_id FROM router_subscribers
    )) AS n_intersect,
    (SELECT COUNT(*) FROM (
        SELECT subscriber_id FROM billing_subscribers
        EXCEPT
        SELECT subscriber_id FROM router_subscribers
    )) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
),
subscriber_avgs AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        ROUND(AVG(resolution_hours), 1) AS avg_hours
    FROM closed_billing
    GROUP BY subscriber_id
)
SELECT subscriber_id, n_tickets, avg_hours
FROM subscriber_avgs
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS avg_city_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, avg_city_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_raw
    FROM monthly_usage
)
SELECT
    subscriber_id,
    ROUND(data_gb, 1) AS usage_oct_gb,
    ROUND(usage_sep_gb, 1) AS usage_sep_gb,
    ROUND(100.0 * (data_gb - usage_sep_gb) / NULLIF(usage_sep_gb, 0), 2) AS usage_change_pct,
    ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
FROM usage_window
WHERE month = '2026-10'
ORDER BY subscriber_id;

-- name: q09_features
WITH ticket_summary AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours,
        NULLIF((
            SELECT COUNT(*)
            FROM tickets AS hp
            WHERE hp.subscriber_id = t.subscriber_id
              AND hp.priority = 'High'
        ), 0) AS high_priority_tickets
    FROM tickets AS t
    GROUP BY t.subscriber_id
),
usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_raw
    FROM monthly_usage
),
october_usage AS (
    SELECT
        subscriber_id,
        ROUND(100.0 * (data_gb - usage_sep_gb) / NULLIF(usage_sep_gb, 0), 2) AS usage_change_pct,
        ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
    FROM usage_window
    WHERE month = '2026-10'
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    t.tickets_90d,
    t.avg_resolution_hours,
    t.high_priority_tickets,
    u.usage_change_pct,
    u.usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers AS s
INNER JOIN plans AS p ON p.plan_id = s.plan_id
LEFT JOIN ticket_summary AS t ON t.subscriber_id = s.subscriber_id
LEFT JOIN october_usage AS u ON u.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
