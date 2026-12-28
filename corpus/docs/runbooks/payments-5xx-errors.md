# Payments 5xx errors

Owner: Team Ledger (payments). Last reviewed: 2026-11-22.

Use this runbook when `payments` returns HTTP 500 errors.

## Symptoms

- `payments` error ratio above 1% for 5 minutes.
- `orders` returns 503 to its callers, because it depends on payments.
- Errors are spread randomly over requests, not tied to one customer.

## Diagnosis

1. Measure the error ratio:

   ```promql
   sum(rate(http_server_request_duration_seconds_count{service_name="payments", http_response_status_code=~"5.."}[5m]))
   /
   sum(rate(http_server_request_duration_seconds_count{service_name="payments"}[5m]))
   ```

2. Find the error in the logs:

   ```logql
   {service_name="payments"} | severity_text="ERROR"
   ```

   Group the messages. One dominant message points at the cause. Common ones:
   - `processor returned error` — the card processor sandbox is failing.
   - `unhandled exception in authorize` — a bug in payments code, often after a deploy.

3. Look at failed spans:

   ```traceql
   { resource.service.name = "payments" && status = error }
   ```

   The span event holds the exception type and message.

4. Check the payments revision history. Random 500 errors that start right after a deploy are almost always the new revision.

## Mitigation

- After a deploy: roll back the payments revision.
- From a configuration flag: revert the flag.
- Processor failure: switch to the fallback processor with `PAYMENTS_PROCESSOR=fallback`.

## Escalation

Team Ledger on-call: `ledger-oncall@example.com`. Tell Team Harbor, because orders shows 503 during the incident.
