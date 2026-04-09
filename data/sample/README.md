# Sample Data

Place sample CSV files here for testing the ingestion pipeline.

## Expected Format

```csv
entity_id,event_timestamp,age,spend_30d,country,is_premium
user_001,2024-01-10 00:00:00,28.0,452.30,US,true
user_002,2024-01-10 00:00:00,34.0,1234.50,GB,false
```

Use `featurestore ingest data/sample/users.csv --group user_profile --features age,spend_30d,country`
