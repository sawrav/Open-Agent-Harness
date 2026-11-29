# Design Document: Security, Sandboxing & Tool Isolation

**Document ID:** OAH-DESIGN-008
**Status:** DRAFT
**Owner:** Security
**Related:** RFC-2026-OAH-001 §11

## 1. Threat Model

* Malicious tool output injection
* Agent infinite loops
* Unrestricted shell access
* Network egress from inference host

## 2. Network Isolation

* vLLM binds to 127.0.0.1 or private VPC
* Gateway is only ingress point
* No public exposure without auth proxy

## 3. Tool Sandboxing

* All agent tools execute in ephemeral Docker containers
* gVisor runtime for syscalls
* Read-only root filesystem, tmpfs for writes
* Network disabled by default, allowlist per tool

## 4. Loop Detection

* MAX_TURNS = 25 per task
* MAX_TOOL_ROUNDS_HARD = 40
* Gateway tracks turn count per request_id

## 5. Input Validation

* Canonicalizer strips non-whitelisted fields
* Tool args validated against JSON schema before dispatch
* File writes limited to workspace directory

## 6. Secrets

* API keys via env vars only
* No secrets in logs
* vLLM --api-key enforced

## 7. Audit

* Log all tool executions with args hash
* Retain 30 days

## 8. Success Criteria

* Zero host escapes in pen test
* Tool execution isolated per request
* Alerts on loop detection
