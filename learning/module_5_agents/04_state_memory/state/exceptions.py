class StateRepositoryError(Exception):
    pass


class StateNotFoundError(StateRepositoryError):
    pass


class StateVersionConflictError(StateRepositoryError):
    pass