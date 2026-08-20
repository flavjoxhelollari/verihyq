# Deployment

## Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create a new Streamlit app from the repository.
3. Entry point: `app/streamlit_app.py`.
4. Keep `VERIHYQ_ENABLE_LOCAL_PATHS` unset for hosted deployments.
5. No API keys or IBM credentials are required for the checker UI.

The public app performs simulation-side certificate construction only. It does not submit jobs to IBM Quantum and must not be described as automatically certifying unmodeled hardware effects.

## Local development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[app,test]"
PYTHONPATH=. streamlit run app/streamlit_app.py
```

To expose a local server-side checkpoint path field during development only:

```bash
VERIHYQ_ENABLE_LOCAL_PATHS=1 PYTHONPATH=. streamlit run app/streamlit_app.py
```

## Release gate

Before deployment:

```bash
pytest -q
python -m compileall -q verihyq app
```

The backend regression suite verifies certificate generation, local-scope behavior, corrupted-certificate rejection, safe artifact loading, and HTML report generation. CI additionally loads the Streamlit landing page.
