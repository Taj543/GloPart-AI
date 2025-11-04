# Contributing to GloPart-AI

Thanks for your interest in contributing! This project is a small educational prototype — contributions are welcome with the following guidelines:

- File issues for bug reports or feature requests.
- For code changes, open a pull request and describe the intention and testing steps.
- Keep changes small and focused (one feature or bugfix per PR).
- Add tests for new functionality (pytest is used).
- Follow existing code style and docstring conventions.

Local development

1. Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run tests:

```bash
PYTHONPATH=. pytest
```

Reporting security issues

If you discover a security issue, please disclose it privately (open an issue with a "security" tag) so maintainers can assess and respond.
