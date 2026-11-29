# Tracing, Compaction Hook & Sandbox Design

## Tracing
* Trace ID propagated via x-trace-id header
* Middleware generates UUID if absent
* Logs and metrics tagged with trace_id

## Compaction Hook
* Token budget exceeded → trigger compaction
* Calls isolated summarisation, updates messages
* Retries request transparently

## Sandbox
* tools/sandbox.py provides Docker/gVisor wrapper
* Tool execution isolated per request
* Network disabled, read-only FS
