-- gvision.sp_get_detections
-- Mirrors analytica.sp_get_detections: same signature and same DetectionEvent[]
-- output shape, so NaturePaaS Live Events can consume gvision by swapping the
-- schema it CALLs (CAMERA_ANALYTICS_BACKEND toggle). Source is the deduped,
-- presence-based `events` log (one row per arrival/departure/plate read) — NOT
-- raw per-frame detections — so a stationary vehicle appears once with dwell.
--
-- Uses JSON_VALUE (MySQL 8.0.21+) so a JSON null yields SQL NULL, not 'null'.

DROP PROCEDURE IF EXISTS gvision.sp_get_detections;

CREATE PROCEDURE gvision.sp_get_detections(
    IN p_camera_ids  TEXT,
    IN p_category    VARCHAR(20),
    IN p_plate       VARCHAR(20),
    IN p_from_dt     VARCHAR(30),
    IN p_to_dt       VARCHAR(30),
    IN p_last_count  INT UNSIGNED
)
BEGIN
    DECLARE v_from DATETIME DEFAULT NULL;
    DECLARE v_to   DATETIME DEFAULT NULL;

    SET p_last_count = LEAST(GREATEST(IFNULL(p_last_count, 10), 1), 100);
    IF p_from_dt IS NOT NULL AND p_from_dt <> '' THEN SET v_from = CAST(p_from_dt AS DATETIME); END IF;
    IF p_to_dt   IS NOT NULL AND p_to_dt   <> '' THEN SET v_to   = CAST(p_to_dt   AS DATETIME); END IF;
    IF p_camera_ids IS NOT NULL AND p_camera_ids = '' THEN SET p_camera_ids = NULL; END IF;
    IF p_category   IS NOT NULL AND p_category   = '' THEN SET p_category   = NULL; END IF;
    IF p_plate      IS NOT NULL AND p_plate      = '' THEN SET p_plate      = NULL; END IF;

    WITH feed AS (
        SELECT
            e.id, e.camera_id, e.occurred_at, e.event_type, e.summary, e.payload,
            -- effective analytica-style category (human -> person; plate/id rows are vehicles)
            CASE
                WHEN e.event_type IN ('Plate Recognised', 'Vehicle Identified') THEN 'vehicle'
                WHEN JSON_VALUE(e.payload, '$.object_type') = 'human'  THEN 'person'
                WHEN JSON_VALUE(e.payload, '$.object_type') = 'animal' THEN 'animal'
                WHEN JSON_VALUE(e.payload, '$.object_type') = 'vehicle' THEN 'vehicle'
                ELSE COALESCE(JSON_VALUE(e.payload, '$.object_type'), 'vehicle')
            END AS category,
            -- presence events carry '$.plate' (often null at arrival); 'Plate Recognised' events
            -- carry the read under '$.plate_text' — take whichever is present.
            COALESCE(JSON_VALUE(e.payload, '$.plate'), JSON_VALUE(e.payload, '$.plate_text')) AS plate
        FROM events e
        WHERE e.event_type IN ('Arrived', 'Departed', 'Plate Recognised', 'Vehicle Identified')
          AND (p_camera_ids IS NULL OR FIND_IN_SET(e.camera_id, p_camera_ids) > 0)
          AND (v_from IS NULL OR e.occurred_at >= v_from)
          AND (v_to   IS NULL OR e.occurred_at <= v_to)
    ),
    ranked AS (
        SELECT f.*,
            ROW_NUMBER() OVER (PARTITION BY f.camera_id ORDER BY f.occurred_at DESC, f.id DESC) AS rn
        FROM feed f
        WHERE (p_category IS NULL OR f.category = p_category)
          AND (p_plate    IS NULL OR f.plate LIKE CONCAT('%', p_plate, '%'))
    )
    SELECT
        r.id                                        AS event_id,
        r.occurred_at                               AS processed_at,
        JSON_VALUE(r.payload, '$.snapshot_url')     AS snapshot_url,
        NULL                                        AS processing_time_ms,
        c.id                                        AS camera_id,
        c.name                                      AS camera_name,
        c.location                                  AS camera_location,
        JSON_OBJECT(
            'detect_vehicles', 1, 'detect_faces', 0, 'detect_people', 1,
            'detect_occupants', 0, 'detect_animals', 1, 'detect_dwell', 1,
            'can_open_barrier', IF(c.barrier_controlled, 1, 0),
            'camera_type',      'GVISION',
            'max_resolution',   CONCAT(IFNULL(c.width, 0), 'x', IFNULL(c.height, 0)),
            'camera_token',     NULL
        )                                           AS camera_attributes,
        JSON_ARRAY(
            JSON_OBJECT(
                'detection_id',  r.id,
                'category',      r.category,
                'confidence',    NULL,
                'bbox',          NULL,
                'dwell_seconds', JSON_VALUE(r.payload, '$.dwell_seconds' RETURNING DECIMAL(10,1)),
                'details',
                    CASE WHEN r.category = 'vehicle' THEN JSON_OBJECT(
                        'license_plate',  COALESCE(JSON_VALUE(r.payload, '$.plate'), JSON_VALUE(r.payload, '$.plate_text')),
                        'vehicle_color',  JSON_VALUE(r.payload, '$.color'),
                        'make',           JSON_VALUE(r.payload, '$.make'),
                        'model',          JSON_VALUE(r.payload, '$.model'),
                        'body_style',     JSON_VALUE(r.payload, '$.body_style'),
                        'vehicle_type',   JSON_VALUE(r.payload, '$.vehicle_type'),
                        'classification', JSON_VALUE(r.payload, '$.classification'),
                        'gv_event',       r.event_type,
                        'moved',          JSON_VALUE(r.payload, '$.moved' RETURNING UNSIGNED)
                    )
                    ELSE JSON_OBJECT(
                        'label',    JSON_VALUE(r.payload, '$.label'),
                        'gv_event', r.event_type
                    )
                    END
            )
        )                                           AS detections
    FROM ranked r
    JOIN cameras c ON c.id = r.camera_id
    WHERE r.rn <= p_last_count
    ORDER BY r.occurred_at DESC;
END
