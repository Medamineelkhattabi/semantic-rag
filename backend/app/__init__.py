"""RAG Intelligence Lab backend."""

import os

# Semantica draws progress bars on stdout, which garbles server logs. Set
# SEMANTICA_DISABLE_PROGRESS=0 to see them.
os.environ.setdefault("SEMANTICA_DISABLE_PROGRESS", "1")
