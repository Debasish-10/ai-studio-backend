import hashlib
import json

from .models import TravelResponseDraft


class ResponseHistory:

    def __init__(self):

        self._fingerprints: set[str] = set()

    def fingerprint(
        self,
        draft: TravelResponseDraft,
    ) -> str:

        normalized = draft.model_dump(mode="json")

        normalized["summary"] = (
            " ".join(draft.summary.split())
        )

        normalized["itinerary"] = [
            " ".join(day.split())
            for day in draft.itinerary
        ]

        if draft.weather is not None:

            normalized["weather"] = (
                " ".join(draft.weather.split())
            )

        serialized = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def register(
        self,
        draft: TravelResponseDraft,
    ) -> bool:

        fingerprint = self.fingerprint(draft)

        if fingerprint in self._fingerprints:
            return False

        self._fingerprints.add(fingerprint)

        return True

    @property
    def total_unique_responses(self) -> int:

        return len(self._fingerprints)