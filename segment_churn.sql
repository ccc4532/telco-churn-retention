-- Reshape selected customer attributes into dimensions, then aggregate once.
WITH segments AS (
    SELECT '合同类型' AS dimension, Contract AS segment, churned FROM customers
    UNION ALL
    SELECT '网络服务', InternetService, churned FROM customers
    UNION ALL
    SELECT '支付方式', PaymentMethod, churned FROM customers
    UNION ALL
    SELECT '在网月数',
        CASE
            WHEN tenure IS NULL THEN '未知'
            WHEN tenure <= 12 THEN '0–12'
            WHEN tenure <= 24 THEN '13–24'
            WHEN tenure <= 48 THEN '25–48'
            ELSE '49+'
        END,
        churned
    FROM customers
)
SELECT dimension,
       COALESCE(segment, '未知') AS segment,
       COUNT(*) AS customers,
       SUM(churned) AS churners,
       AVG(churned) AS churn_rate
FROM segments
GROUP BY dimension, COALESCE(segment, '未知')
ORDER BY dimension, churn_rate DESC, segment;
