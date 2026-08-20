# Security

The public VeriHyQ checker accepts model artifacts. Treat artifact loading as a security boundary.

- `.pt/.pth` checkpoints are loaded through `torch.load(..., weights_only=True)` only.
- Arbitrary pickled Python objects are rejected.
- NumPy anchor files are loaded with `allow_pickle=False`.
- Uploaded files are size-limited in the public Streamlit UI.
- The hosted UI does not expose server filesystem paths unless `VERIHYQ_ENABLE_LOCAL_PATHS=1` is explicitly set by a local developer.

Do not replace safe loading with unrestricted `torch.load` in a public deployment.

Security issues should be reported privately to the repository maintainers rather than posted with exploit details in a public issue.
