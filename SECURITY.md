# Security policy

The VeriHyQ checker treats model artifacts as untrusted input. For public deployment, run with `VERIHYQ_PUBLIC_DEMO=1`; demo-only mode does not expose arbitrary PyTorch uploads or server filesystem paths.

For local audits, `.pt/.pth` files are loaded with `torch.load(..., weights_only=True)`, arbitrary pickled Python objects are rejected, NumPy anchors use `allow_pickle=False`, and model schema/tensor shapes are validated before loading.
