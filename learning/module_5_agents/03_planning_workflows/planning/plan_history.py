from .models import ExecutionPlan
from .fingerprint import PlanFingerprinter


class PlanHistory:

    def __init__(self):

        self.fingerprinter = PlanFingerprinter()

        self._fingerprints: set[str] = set()

        self._history: list[str] = []

    def contains(
        self,
        plan: ExecutionPlan,
    ) -> bool:

        fingerprint = self.fingerprinter.generate(plan)

        return fingerprint in self._fingerprints

    def register(
        self,
        plan: ExecutionPlan,
    ) -> bool:

        fingerprint = self.fingerprinter.generate(plan)

        if fingerprint in self._fingerprints:
            return False

        self._fingerprints.add(fingerprint)

        self._history.append(fingerprint)

        return True

    def get_history(self) -> list[str]:

        return self._history.copy()

    @property
    def total_unique_plans(self) -> int:

        return len(self._fingerprints)