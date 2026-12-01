# Acme Cloud Corp — Engineering & On-Call Runbook

## 1. Deployment & CI/CD
All production deployments go through GitHub Actions. Direct pushes to `main` are blocked; every pull request requires at least 2 approving reviews and passing unit/integration tests.
Canary deployments roll out to 5% of production traffic for 15 minutes before promoting to 100%. Automatic rollback triggers if HTTP 5xx error rate exceeds 1.0% or p99 latency exceeds 800ms.

## 2. On-Call Rotation
Primary on-call shifts last 7 days, rotating every Monday at 09:00 UTC. Engineers receive a $500 weekly on-call stipend plus compensatory time off if paged between 00:00 and 06:00 local time.
PagerDuty escalates unacknowledged Sev-1 alerts to the secondary on-call after 5 minutes, and to the Engineering Manager after 15 minutes.

## 3. Database & Backups
Production PostgreSQL clusters run on AWS RDS with Multi-AZ failover enabled. Automated daily snapshots are retained for 35 days, and point-in-time recovery (PITR) is enabled.
Manual schema migrations must be backward-compatible and tested in staging before production execution.

## 4. Service Level Objectives (SLOs)
- **Core API Availability:** 99.95% monthly uptime.
- **Search & RAG Latency:** p95 under 1,200ms.
- **Post-Incident Reviews (PIR):** Required within 48 hours for all Sev-1 and Sev-2 incidents, following a blameless format.
