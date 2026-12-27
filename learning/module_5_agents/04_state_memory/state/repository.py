from abc import ABC, abstractmethod

from .models import (
    TravelState,
    ThreadTravelState
)


class TravelStateRepository(ABC):

    @abstractmethod
    def get_or_create(
        self,
        user_id: str,
        thread_id: str
    ) -> ThreadTravelState:
        pass

    @abstractmethod
    def get(
        self,
        user_id: str,
        thread_id: str
    ) -> ThreadTravelState:
        pass

    @abstractmethod
    def save(
        self,
        user_id: str,
        thread_id: str,
        state: TravelState,
        expected_version: int
    ) -> ThreadTravelState:
        pass

    @abstractmethod
    def reset(
        self,
        user_id: str,
        thread_id: str,
        expected_version: int
    ) -> ThreadTravelState:
        pass