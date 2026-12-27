class ConversationError(Exception):
    pass


class ThreadNotFoundError(ConversationError):
    pass


class RunNotFoundError(ConversationError):
    pass


class InvalidRunTransitionError(ConversationError):
    pass


class ActiveRunError(ConversationError):
    pass