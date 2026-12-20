"""Signal sources: data beyond prices that strategies can trade on.

A collector is plain code with no AI in it. It runs outside the sandbox in the live loop,
downloads one source and saves it to signals/<name>.csv in long form:

    date, symbol, field, value

`date` is the day the information became PUBLIC, not the day it happened, so a strategy
never sees something before the world could. `symbol` is a ticker, or "*" for data about
the whole market.

Collectors run only when their name is listed in sources.toml, so each new source needs
Josh's approval. Strategies get the data as extra columns named sig_<source>_<field>: on day t,
the newest value published on or before day t.
"""
