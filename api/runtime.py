"""All our players use the caller's loop, so close poke-env's unused default loop."""

import atexit
import poke_env.concurrency as concurrency


def close_unused_loop():
    # Pinned poke-env 0.16.1 waits without a timeout in its atexit handler.
    # That hangs in environments where socket wakeups are restricted.
    atexit.unregister(concurrency.__clear_loop)
    loop = concurrency.POKE_LOOP
    if not loop.is_closed():
        loop.call_soon_threadsafe(loop.stop)
        concurrency._t.join(timeout=1)
        if not concurrency._t.is_alive():
            loop.close()
