-- Run once in phpMyAdmin on database `salon_vision` (SQL tab).
-- If a line errors with "Duplicate column", skip that line — it already exists.

ALTER TABLE model_results ADD COLUMN image_path VARCHAR(512) NULL AFTER service_id;
ALTER TABLE model_results ADD COLUMN label VARCHAR(128) NULL AFTER image_path;
ALTER TABLE model_results ADD COLUMN confidence DECIMAL(6,4) NULL AFTER label;
ALTER TABLE model_results ADD COLUMN bbox_json JSON NULL AFTER confidence;
