"""Allow ``python -m patient2agent.submission`` as an alias for ``p2a-example``."""

import sys

from patient2agent.submission.example import main

sys.exit(main())
