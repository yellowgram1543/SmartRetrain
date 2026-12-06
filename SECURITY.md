# Security Policy

## Supported Versions

Security fixes are applied to the latest commit on the `main` branch.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately via GitHub's **Security → Report a vulnerability** (Private Vulnerability Reporting) tab on this repository. Include:

- A clear description of the issue and affected component(s)
- Steps to reproduce or a minimal proof of concept
- Any suggested remediation

We will acknowledge receipt promptly and coordinate a fix before public disclosure.

## Security Notes for Local Deployment

- SmartRetrain serializes trained models using `joblib` with SHA-256 integrity checks (`src/model_engine/artifacts.py`). Only load model artifacts produced by trusted local training jobs, as pickle/joblib deserialization executes code.
- The default FastAPI backend is designed for single-host local or private-network execution (`127.0.0.1:8000`). Do not expose the API directly to the public internet without adding authentication, TLS termination, and rate limiting.
