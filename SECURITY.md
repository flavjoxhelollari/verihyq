# Security and data handling

Use `VERIHYQ_PUBLIC_DEMO=1` for public deployments. This mode restricts the Streamlit interface to the synthetic demo and disables visitor checkpoint uploads and server path selection.

For local audits, prefer checkpoints from trusted sources. The [loader](verihyq/manifest.py) uses restricted PyTorch loading, disables pickle for NumPy anchors and checks the model schema and tensor shapes. These checks cannot prevent all resource exhaustion. Review inputs and use an isolated environment for unfamiliar artifacts.

The CPU example and figure scripts need no credentials. For optional hardware work, use the runtime environment or the hidden prompt in [cell 30](colab_cells/30_set_ibm_token_template.py). Keep credentials, checkpoint files, raw measurement records and job identifiers out of public issues and commits.

Report sensitive findings privately to the repository maintainer. Do not post tokens or private artifacts in a public issue.
