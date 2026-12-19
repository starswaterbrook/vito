import cProfile
import io
import logging
import pstats
from collections.abc import Callable
from functools import wraps

logger = logging.getLogger("Profiler")


def profiler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        pr = cProfile.Profile()
        pr.enable()

        result = func(*args, **kwargs)

        pr.disable()
        s = io.StringIO()

        sortby = pstats.SortKey.CUMULATIVE
        ps = pstats.Stats(pr, stream=s).sort_stats(sortby)

        ps.print_stats(15)
        logger.info("Profiling %s", func.__name__)
        for line in s.getvalue().splitlines():
            logger.info("%s", line)

        return result

    return wrapper
